"""One run's durable decisions around the native PZ1 generator and TRAIN views."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from threading import Event
import json
import math
import time

from ..synthetic_plates import batch as native
from ..synthetic_plates.grammar import ALPHABET,canonical_hash,plan_numbers
from . import dynamic_mz_data as data
from . import dynamic_mz_state as state
from .dynamic_mz_policy import ConsistencyError,decide,normalize,decision_sha,verify_decision,SCHEMA,floor_percent

REQUEST_SCHEMA='alpr.dynamic_mz_request.v1'
REQUEST_SCHEMA_V2='alpr.dynamic_mz_request.v2'
REQUEST_SCHEMA_V3='alpr.dynamic_mz_request.v3'


def request(value):
    if not value:return None
    schema=value.get('schema')
    modern=schema in (REQUEST_SCHEMA_V2,REQUEST_SCHEMA_V3)
    allowed={'schema','policy','recipe'}|({'effect_set','selection','readout'} if modern else set())|({'experiment'} if schema==REQUEST_SCHEMA_V3 else set())
    if schema not in (REQUEST_SCHEMA,REQUEST_SCHEMA_V2,REQUEST_SCHEMA_V3) or set(value)-allowed:
        raise ValueError('Nieobsługiwana konfiguracja dynamicznego treningu MZ.')
    policy=normalize(value.get('policy'))
    if not policy['enabled']:return None
    result=dict(schema=schema,policy=policy,recipe=value.get('recipe'))
    if modern:
        from .pz1_effect_sets import validate
        result['effect_set']=validate(value.get('effect_set'))
        selection=value.get('selection',{'mode':'targeted'})
        if selection.get('mode') not in ('targeted','random_control') or set(selection)-{'mode','schedule'}:raise ValueError('Nieznany dobór nowych tablic.')
        if selection['mode']=='random_control':
            schedule=selection.get('schedule',{})
            if schedule.get('schema')!='alpr.dynamic_mz_count_schedule.v1' or set(schedule)-{'schema','events','source_run'}:
                raise ValueError('Niezgodny harmonogram kontroli losowej.')
            epochs=set()
            for event in schedule.get('events',[]):
                if set(event)!={'epoch','accepted_images'} or any(type(event[k]) is not int or event[k]<1 for k in event) or event['epoch'] in epochs:
                    raise ValueError('Harmonogram może zawierać tylko różne epoki i dodatnie liczby obrazów.')
                epochs.add(event['epoch'])
        result['selection']=json.loads(json.dumps(selection))
        from .dynamic_mz_readout import policy as readout_policy
        result['readout']=readout_policy(value.get('readout'))
    if schema==REQUEST_SCHEMA_V3:
        from .mz_staged_policy import normalize as staged
        experiment=dict(value.get('experiment') or {})
        if set(experiment)-{'plan','purpose','replay_control','capture_inputs'}:raise ValueError('Nieznane ustawienie nowej serii MZ.')
        purpose=experiment.get('purpose','research')
        if purpose not in ('technical','research'):raise ValueError('Nieznany cel serii MZ.')
        for key in ('replay_control','capture_inputs'):
            if type(experiment.get(key,False)) is not bool:raise ValueError('Nieprawidłowa opcja serii MZ.')
        result['experiment']=dict(plan=staged(experiment.get('plan')),purpose=purpose,
                                  replay_control=experiment.get('replay_control',False),capture_inputs=experiment.get('capture_inputs',False))
    return result


def seed_for(seed,decision,attempt=0):
    return int(canonical_hash(dict(seed=int(seed),decision=int(decision),attempt=int(attempt)))[:8],16)&0x7fffffff


def _allocate(entries,count):
    total=sum(r['count'] for r in entries)
    values=[]
    for i,row in enumerate(entries):
        exact=count*row['count']/total;whole=math.floor(exact)
        values.append([i,dict(row,count=whole),exact-whole])
    for value in sorted(values,key=lambda v:(-v[2],v[0]))[:count-sum(v[1]['count'] for v in values)]:value[1]['count']+=1
    return [v[1] for v in values if v[1]['count']]


class DynamicRun:
    def __init__(self,owner,source,model_file,spec,*,resume_from=None,test_hooks=None):
        self.owner=owner;self.run=owner.current_run;self.run_id=self.run.id
        self.execution_device=self.run.device
        self.root=Path(self.run.output_dir)/'dynamic_mz';self.spec=request(spec)
        if self.spec is None:raise ValueError('Dynamiczny przebieg wymaga jawnego włączenia.')
        if self.run.training_target not in ('char','character'):raise ValueError('Dynamiczne uzupełnianie dotyczy tylko MZ Detect.')
        self.test_hooks=dict(test_hooks or {})
        self.series_node=getattr(owner,'_mz_series_node',None)
        if self.spec.get('experiment') and not self.series_node:raise ConsistencyError('Porównanie etapowe wymaga planu nowej serii.')
        from ..config import CONFIG
        self.frozen=data.prepare(source,self.root,self.spec['policy'],recipe=self.spec.get('recipe'),
            workspace=CONFIG.WORKSPACE_DIR,run_id=self.run_id,checkpoint_sha256=native.sha(model_file),
            execution_device=self.run.device,source_proof=getattr(owner,'_dynamic_source_proof',None),
            effect_set=self.spec.get('effect_set'),selection=self.spec.get('selection'),readout=self.spec.get('readout'),
            series=getattr(owner,'_mz_series_descriptor',None))
        self.effect_schedule=None
        if self.frozen.get('effect_set'):
            from .pz1_effect_sets import Schedule
            self.effect_schedule=Schedule(self.root/'effect_schedule',self.frozen['effect_set'])
        self.path,self.revision=data.active_revision(self.root)
        self.resume_state=self.resume_pointer=None
        if resume_from:self.resume_state,self.resume_pointer=state.load(self.root,resume_from)
        self.seed=int((self.run.training_protocol_requested or {}).get('seed',0))
        self.completed=set()
        self.cancel=Event();self.latest_measurement=None
        existing_measurements=sorted((self.root/'measurements').glob('*.json'))
        if existing_measurements:self.latest_measurement=data.checked(native.read(existing_measurements[-1]),'alpr.dynamic_mz_measurement.v1')
        self._fresh_fork=False
        if getattr(owner,'_mz_series_fork',None) and not resume_from:
            from .mz_series_state import fork_into
            fork=owner._mz_series_fork
            self.resume_state,self.fork_record=fork_into(self,fork['root'],fork['epoch'])
            self._fresh_fork=True
        self.pending_gradient_evidence=[]
        self._refresh_summary()

    @property
    def yaml_path(self):return self.path/'data.yaml'

    def _emit(self,message):
        if self.owner.on_progress:
            self.owner.on_progress(100*int(getattr(self.run,'current_epoch',0))/max(1,self.run.epochs),message)

    def _refresh_summary(self):
        rows=self.decisions()
        summary=dict(schema='alpr.dynamic_mz_summary.v1',directory='dynamic_mz',run_id=self.run_id,
            policy=self.frozen['policy'],evaluation_domain=self.frozen['evaluation_domain'],
            frozen_sha256=self.frozen['sha256'],initial_images=self.frozen['initial_images'],
            current_images=len(self.revision['train']),added_images=self.revision['added_images'],
            active_revision=self.revision['revision_id'],composition=self.revision['composition'],
            decision_count=len(rows),last_decision=rows[-1]['summary'] if rows else None,
            resume=data.read_optional(self.root/'resume.json'),generator_backend=self.frozen['generator_backend'])
        if self.effect_schedule:
            from .dynamic_mz_usage import read_events
            used={i for e in read_events(self.root/'optimizer_usage.jsonl') for i in e['new_image_ids']}
            summary['effect_profiles']=self.effect_schedule.summary(used)
        if self.latest_measurement and self.latest_measurement.get('readout'):
            summary['readout']={k:self.latest_measurement['readout'][k] for k in ('epoch','plates','exact_matches','exact_match_rate','cer','no_read','weights_sha256')}
        snapshot=dict(self.run.training_protocol_snapshot or {});snapshot['dynamic_mz']=summary
        self.run.training_protocol_snapshot=snapshot
        self.owner.history.update_run(self.run_id,training_protocol_snapshot=snapshot)
        data.save(self.root/'summary.json',summary)

    def decisions(self):
        return [native.read(p) for p in sorted((self.root/'decisions').glob('*.json'))] if (self.root/'decisions').exists() else []

    def _decision_path(self,key):return self.root/'decisions'/(key+'.json')

    def _fault(self,point):
        hook=self.test_hooks.get('fault')
        if hook:hook(point,self)

    def reachable(self):
        cfg=self.frozen['recipe']
        # The existing grammar computes feasibility, including restricted prefixes
        # and suffix positions. No grammar/class-map changes for a weak class.
        entries=[dict(row,count=1) for row in cfg['entries']]
        _,plan=plan_numbers({},self.seed,mode='targeted',targets={c:1 for c in ALPHABET},entries=entries)
        return set(ALPHABET)-set(plan['unreachable'])

    def on_boundary(self,runtime,measurement,*,intervention=False):
        epoch=runtime.epoch+1
        if epoch in self.completed:return
        if measurement is None or measurement.get('epoch')!=epoch or measurement.get('source')!='current_epoch_validator':
            raise ConsistencyError('Brak aktualnej, pełnej walidacji z bieżącej epoki.')
        data.verify_frozen(self.root)
        from .dynamic_mz_usage import at_measurement,complete_provenance
        measurement=dict(measurement,optimizer_updates=runtime.dynamic_optimizer_updates,batches_seen=runtime.dynamic_batches_seen,
            presentations=getattr(runtime,'dynamic_presentations',None),
            learning_rates=[g.get('lr') for g in getattr(getattr(runtime,'optimizer',None),'param_groups',())],
            image_usage=at_measurement(self.root,self.revision,epoch,runtime.dynamic_optimizer_updates,
            pending=runtime.dynamic_gradient_images,complete=complete_provenance(runtime),
            terminal=epoch>=runtime.epochs or (runtime.stop and not self.owner.should_pause)))
        measurement=data.sealed(measurement)
        data.save(self.root/'measurements'/f'epoch_{epoch:06d}.json',measurement)
        self.latest_measurement=measurement
        for previous in self.decisions():
            if previous.get('added_images',0)<=0 or previous['epoch']>=epoch:continue
            usage=next((r for r in measurement['image_usage']['revisions'] if r['decision_key']==previous['key']),None)
            changed=False
            if previous.get('after_measurement') is None:
                previous.update(after_measurement=f'measurements/epoch_{epoch:06d}.json',
                    after_ap50={r['char']:r['ap50'] for r in measurement['rows']},
                    after_metrics={r['char']:{k:r.get(k) for k in ('ap50','ap50_95')} for r in measurement['rows']});changed=True
            if usage and usage['used_unique_images'] and not previous.get('first_measurement_after_update'):
                previous.update(first_measurement_after_update=f'measurements/epoch_{epoch:06d}.json',
                                images_used_at_first_measurement=usage['used_unique_images']);changed=True
            if changed:data.save(self._decision_path(previous['key']),previous)
        if self.series_node and not intervention:
            self._checkpoint(runtime)
            from .mz_series_state import anchor
            anchor(self,runtime)
            self.completed.add(epoch);self._refresh_summary()
            if epoch>=self.series_node['end_epoch'] or self.owner.should_stop or self.owner.should_pause:runtime.stop=True
            return
        # Fill the next measured value in the existing decision, never substitute
        # a global score or a final best.pt evaluation.
        for previous in self.decisions():
            if previous.get('after_measurement') is None and previous['epoch']<epoch and (
                    epoch%self.frozen['policy']['interval_epochs']==0 or runtime.stop or epoch==runtime.epochs):
                previous['after_measurement']=f'measurements/epoch_{epoch:06d}.json'
                previous['after_ap50']={r['char']:r['ap50'] for r in measurement['rows']}
                previous['after_metrics']={r['char']:{k:r.get(k) for k in ('ap50','ap50_95')} for r in measurement['rows']}
                data.save(self._decision_path(previous['key']),previous)
        rows=measurement['rows']
        override=self.test_hooks.get('control_metrics')
        if override is not None:rows=override(epoch,json.loads(json.dumps(rows)))
        stopping=bool(runtime.stop or self.owner.should_stop or self.owner.should_pause)
        selection=self.frozen.get('selection',{})
        random_control=selection.get('mode')=='random_control'
        if self.series_node and random_control:
            # Deliberately no top-N call and no target-class data in this request.
            plan=self.spec['experiment']['plan']
            decision=dict(schema='alpr.mz_staged_decision.v1',epoch=epoch,policy=self.frozen['policy'],staged=plan,
                policy_sha256=canonical_hash(plan),metric=plan['metric'],initial_images=self.frozen['initial_images'],
                train_before=len(self.revision['train']),added_before=self.revision['added_images'],rows=[],
                selected_classes=[],primary_requests={},goals={},unreachable={},budget_images=0,reason='random_control_no_event',
                median_ap50=None,median_score=None,selection_cutoff=None)
        elif self.series_node:
            from .mz_staged_policy import select
            decision=select(self.spec['experiment']['plan'],self.frozen['policy'],rows,initial_images=self.frozen['initial_images'],
                current_images=len(self.revision['train']),added_images=self.revision['added_images'],reachable=self.reachable(),
                epoch=epoch,total_epochs=runtime.epochs,stopping=stopping)
        else:decision=decide(self.frozen['policy'],rows,initial_images=self.frozen['initial_images'],
            current_images=len(self.revision['train']),added_images=self.revision['added_images'],reachable=self.reachable(),
            epoch=epoch,total_epochs=runtime.epochs,stopping=stopping and epoch<runtime.epochs)
        if random_control:
            count=next((e['accepted_images'] for e in selection['schedule']['events'] if e['epoch']==epoch),0)
            if count and (epoch==runtime.epochs or stopping):count=0
            policy=self.frozen['policy']
            caps=dict(block_percent=floor_percent(len(self.revision['train']),policy['block_percent']),block_images=policy['block_images'],
                      total_remaining=max(0,floor_percent(self.frozen['initial_images'],policy['total_percent'])-self.revision['added_images']))
            if count>min(caps.values()):raise ConsistencyError('Harmonogram losowy przekracza niezmienione limity przyrostu.')
            decision.update(selection_mode='random_control',goals={},budget_images=count,
                            limits=caps,limiting_factors=[],
                            reason='random_control_schedule' if count else decision['reason'] if epoch==runtime.epochs or stopping else 'random_control_no_event',
                            median_ap50=None,median_score=None,selection_cutoff=None)
            for row in decision['rows']:row.update(weak=False,deficit=None)
        key=f'{epoch:06d}_'+canonical_hash(dict(run=self.run_id,epoch=epoch,input=self.revision['sha256'],policy=decision['policy_sha256']))[:20]
        decision.update(key=key,input_revision=self.revision['revision_id'],input_revision_sha256=self.revision['sha256'],
            measurement=f'measurements/epoch_{epoch:06d}.json',weights_sha256=measurement['weights_sha256'],
            measurement_sha256=measurement['sha256'],
            used_ema=measurement['used_ema'],ema_updates=measurement['ema_updates'],after_measurement=None,
            controlled_metrics_test=override is not None,state='prepared',added_images=0,actual_added_occurrences={},
            summary=dict(epoch=epoch,reason=decision['reason'],train_before=len(self.revision['train']),added_images=0,train_after=len(self.revision['train'])))
        if self.frozen['policy']['schema']==SCHEMA and not self.series_node:
            # Pure arithmetic only: no generator call, RNG use or TRAIN publication.
            comparison={}
            for metric in ('ap50','ap50_95'):
                variant=decide(dict(self.frozen['policy'],metric=metric),measurement['rows'],
                    initial_images=self.frozen['initial_images'],current_images=len(self.revision['train']),
                    added_images=self.revision['added_images'],reachable=self.reachable(),epoch=epoch,
                    total_epochs=runtime.epochs,stopping=stopping and epoch<runtime.epochs)
                comparison[metric]={k:variant[k] for k in ('median_score','selection_cutoff','reason','goals','budget_images')}
            data.save(self.root/'diagnostics'/f'epoch_{epoch:06d}.json',dict(
                schema='alpr.dynamic_mz_metric_comparison.v1',scope='same_measurement_counterfactual_not_executed',
                measurement_sha256=measurement['sha256'],epoch=epoch,comparisons=comparison))
        if decision['reason']=='between_boundaries':
            self.completed.add(epoch);self._checkpoint(runtime);self._refresh_summary();return
        existing=self._decision_path(key)
        if existing.exists():raise ConsistencyError('Decyzja tej epoki już istnieje; użyj jej zapisanego wznowienia.')
        decision['decision_sha256']=decision_sha(decision)
        data.save(existing,decision)
        pending=key if decision['goals'] or (random_control and decision['budget_images']) else None
        self._checkpoint(runtime,pending_decision=pending)
        self.completed.add(epoch)
        if pending:self.complete_decision(key)
        else:
            decision['state']='skipped';data.save(existing,decision)
            from .dynamic_mz_text import REASONS
            self._emit(f'Po {epoch}. epoce nie dodano obrazów. {REASONS.get(decision["reason"],decision["reason"])}')
        self._refresh_summary()
        if self.owner.should_stop or self.owner.should_pause:
            runtime.stop=True

    def _checkpoint(self,runtime,*,pending_decision=None):
        path,pointer=state.checkpoint(runtime,self,pending_decision=pending_decision)
        self.run.last_weights=str(path)
        self.owner.history.update_run(self.run_id,last_weights=str(path),current_epoch=pointer['epoch'])

    def resume_pending(self):
        if self.resume_state is None:return
        key=self.resume_state.get('pending_decision')
        if key:self.complete_decision(key)
        self.path,self.revision=data.active_revision(self.root)
        self._refresh_summary()

    def _batch_progress(self,decision,folder):
        directories=[p for p in folder.iterdir() if p.is_dir() and (p/'generation_journal.jsonl').is_file()]
        if len(directories)>1:raise ConsistencyError('Decyzja ma więcej niż jeden dziennik generacji.')
        accepted=self._generation_chars;count=self._generation_count;reserved=self._generation_reserved;rejected=self._generation_rejected
        for directory in directories:
            identity=directory.name.lstrip('.').removesuffix('.pending')
            with (directory/'generation_journal.jsonl').open('rb') as stream:
                stream.seek(self._generation_offsets.get(identity,0))
                while line:=stream.readline():
                    if not line.endswith(b'\n'):break  # the native recovery owns an uncommitted tail
                    entry=json.loads(line)
                    text=entry.get('text') or (entry.get('item') or {}).get('text')
                    if text:reserved.add(canonical_hash(text))
                    if entry['status']=='accepted':
                        item=entry['item'];accepted.update(data.label_histogram(directory/item['label_path']));count+=1
                    else:rejected[entry.get('reason_code','QUALITY_REJECTED')]+=1
                    self._generation_offsets[identity]=stream.tell()
        self._generation_count=count
        self._generation_account=dict(accepted_images=count,characters=dict(accepted),reserved=sorted(reserved),rejections=dict(rejected))
        done=bool(decision['goals']) and all(accepted[c]>=n for c,n in decision['goals'].items())
        self._generation_goal_reached=done or count>=decision['budget_images']
        if self.owner.should_stop or self.owner.should_pause:self.cancel.set()

    def complete_decision(self,key):
        decision=verify_decision(native.read(self._decision_path(key)))
        pointer=data.read_optional(self.root/'resume.json')
        if pointer.get('pending_decision')==key and pointer.get('decision_sha256')!=decision['decision_sha256']:
            raise ConsistencyError('Decyzja nie odpowiada pełnemu checkpointowi tej epoki.')
        if decision['state'] in ('completed','empty'):
            if decision.get('revision_id'):data.activate(self.root,self.root/'revisions'/decision['revision_id'])
            self.path,self.revision=data.active_revision(self.root);return
        if decision['input_revision']!=self.revision['revision_id'] or decision['input_revision_sha256']!=self.revision['sha256']:
            # A committed publication may have preceded the final journal write.
            if self.revision.get('decision_key')==key:
                self._finish_decision(decision,self.path);return
            raise ConsistencyError('Decyzja ma inną wersję wejściową TRAIN.')
        if decision.get('revision_id'):
            self._finish_decision(decision,self.root/'revisions'/decision['revision_id']);return
        folder=self.root/'batches'/key;folder.mkdir(parents=True,exist_ok=True)
        reserved=set(self.frozen['reserved_number_hashes'])
        fork=data.read_optional(self.root/'fork.json')
        if fork:
            from .mz_series_state import FORK
            data.checked(fork,FORK);reserved.update(fork['reserved_number_hashes'])
        for prior in self.decisions():
            if prior['epoch']<decision['epoch']:reserved.update(prior.get('reserved_number_hashes',[]))
        cfg=json.loads(json.dumps(self.frozen['recipe']))
        cfg.update(seed=seed_for(self.seed,decision['epoch']//self.frozen['policy']['interval_epochs']),mode='targeted',
            targets=decision['goals'],reserved_number_hashes=sorted(reserved),unique_numbers=True,
            entries=_allocate(cfg['entries'],decision['budget_images']),execution_backend=self.frozen['generator_backend'])
        if self.frozen.get('selection',{}).get('mode')=='random_control':cfg.update(mode='random',targets={})
        if self.effect_schedule:
            cfg.pop('effect_presets',None)
            cfg.update(effect_set=self.frozen['effect_set'],clean_percent=0)
        elif cfg.get('effect_presets'):
            originals=cfg['effect_presets'];capacity=sum(r['count'] for r in self.frozen['recipe']['entries'])
            quotas=[dict(index=i,count=row['counts'].get('train',0)) for i,row in enumerate(originals)]
            assigned=sum(row['count'] for row in quotas)
            if assigned>capacity:raise ConsistencyError('Receptura efektów przekracza liczbę obrazów PZ1.')
            if capacity>assigned:quotas.append(dict(index=None,count=capacity-assigned))
            allocation=_allocate(quotas,decision['budget_images'])
            projected=[dict(originals[row['index']],counts={'train':row['count']}) for row in allocation if row['index'] is not None]
            if projected:cfg.update(effect_presets=projected,clean_percent=0,variants=1)
            else:cfg.pop('effect_presets');cfg.update(clean_percent=100,variants=1)
        if decision.get('generation_config') and decision['generation_config']!=cfg:
            raise ConsistencyError('Zmieniła się receptura wznawianej decyzji.')
        decision.update(generation_config=cfg,reserved_before=sorted(reserved),state='generating')
        data.save(self._decision_path(key),decision)
        self._generation_account={};self._generation_goal_reached=False;self.cancel.clear()
        self._generation_offsets={};self._generation_chars=Counter();self._generation_count=0
        self._generation_reserved=set();self._generation_rejected=Counter()
        self._batch_progress(decision,folder)
        self._emit(f'Po {decision["epoch"]}. epoce: przygotowanie nowych tablic TRAIN.')
        started=time.perf_counter()
        from .dynamic_mz_device import generator_backend
        with state.preserve_rng():
            from .resource_monitor import sample_system_memory
            import psutil
            memory=psutil.virtual_memory()
            decision['generation_memory_available_bytes']=memory.available
            if memory.available<192*1024**2:raise MemoryError('Za mało wolnego RAM na generowanie przy modelu w pamięci. Pełny checkpoint zachowano.')
            backend=generator_backend(self.frozen['generator_backend']['kind'],self.execution_device)
            try:
                if backend.description!=self.frozen['generator_backend']:raise ConsistencyError('Zmienił się zapisany backend generatora.')
                if backend.kind=='gpu':
                    import torch
                    if torch.cuda.is_initialized() and torch.cuda.mem_get_info()[0]<128*1024**2:
                        raise MemoryError('Brak pamięci GPU na generację przy pozostającym w pamięci modelu. Pełny checkpoint zachowano.')
                generated=native.generate_batch(folder,'TRAIN',cfg,backend=backend,cancel=self.cancel,
                    progress=lambda _:self._batch_progress(decision,folder),stop_when=lambda:self._generation_goal_reached,
                    effect_schedule=self.effect_schedule)
            except native.NoQualifiedSamplesError as exc:
                rejected=Path(exc.directory).resolve()
                if not rejected.is_relative_to(folder.resolve()):raise ConsistencyError('Obcy dziennik odrzuconych prób.') from exc
                report=native.read(rejected/'qualification_summary.json')
                account=report['summary']['qualification_accounting']
                if (report['state']!='no_qualified_output' or account['accepted_outputs']!=0
                        or account['unprocessed_requests']!=0 or account['rejected_requests']!=account['processed_requests']):
                    raise ConsistencyError('Niepełne rozliczenie odrzuconej partii.') from exc
                generated=dict(path=str(rejected),state='no_qualified_output',summary=report['summary'])
            finally:backend.close()
        self._batch_progress(decision,folder)
        decision.update(generation_seconds=time.perf_counter()-started,generation=generated,
                        reserved_number_hashes=sorted(reserved|set(self._generation_account['reserved'])),
                        rejections=self._generation_account['rejections'],actual_added_occurrences=self._generation_account['characters'])
        data.save(self._decision_path(key),decision)
        if generated['state']=='paused':raise InterruptedError('Generowanie wstrzymane; dziennik i checkpoint zachowano.')
        if not self._generation_account['accepted_images']:
            decision.update(state='empty',unmet_goals=dict(decision['goals']));decision['summary']['reason']='all_attempts_rejected'
            data.save(self._decision_path(key),decision);self._refresh_summary();return
        self._fault('before_publish')
        destination=self.root/'revisions'/f'r{self.revision["revision_index"]+1:06d}'
        result=native.compose_train(self.path,generated['path'],destination,
            reference_context=dict(decision_key=key,budget_images=decision['budget_images'],reserved_before=decision['reserved_before']))
        decision.update(revision_id=destination.name,revision_sha256=result['manifest_sha256'],state='published')
        data.save(self._decision_path(key),decision)
        self._fault('after_publish')
        self._finish_decision(decision,destination)

    def _finish_decision(self,decision,path):
        record=data.verify_revision(path)
        if record['decision_key']!=decision['key']:raise ConsistencyError('Opublikowana rewizja należy do innej decyzji.')
        data.activate(self.root,path);self.path,self.revision=Path(path),record
        actual={c:record['histogram'][c]-native.read(self.root/'revisions'/decision['input_revision']/'dynamic_train_manifest.json')['histogram'][c] for c in ALPHABET}
        decision.update(state='completed',revision_id=record['revision_id'],revision_sha256=record['sha256'],
            added_images=record['addition_count'],actual_added_occurrences=actual,
            unmet_goals={c:n-actual[c] for c,n in decision['goals'].items() if actual[c]<n})
        decision['summary'].update(added_images=decision['added_images'],train_after=len(record['train']),reason='added')
        data.save(self._decision_path(decision['key']),decision)
        # Future random control consumes counts/epochs only, never weak symbols.
        data.save(self.root/'replay_schedule.json',dict(schema='alpr.dynamic_mz_count_schedule.v1',
            source_run=self.run_id,events=[dict(epoch=d['epoch'],accepted_images=d['added_images']) for d in self.decisions() if d['state']=='completed']))
        self._refresh_summary()
        self._emit(f'Po {decision["epoch"]}. epoce dodano {decision["added_images"]} obrazy. Zbiór treningowy wzrósł z {decision["train_before"]} do {len(record["train"])} obrazów.')

    def append_usage(self,event):
        from .dynamic_mz_usage import append
        append(self.root,'optimizer_usage.jsonl',event)
