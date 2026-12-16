from types import SimpleNamespace
from copy import deepcopy
import random

import numpy as np
import torch

from auto_annotation_tool.training import dynamic_mz_state as state


def test_full_state_restores_pending_gradients_and_optimizer_buffers(tmp_path):
    torch.manual_seed(14);random.seed(14);np.random.seed(14)
    model=torch.nn.Linear(3,2)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    for _ in range(2):
        model(torch.ones(2,3)).square().sum().backward();optimizer.step();optimizer.zero_grad()
    model(torch.ones(1,3)).square().sum().backward()  # a genuine unstepped tail
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=1,gamma=.9)
    runtime=SimpleNamespace(model=model,optimizer=optimizer,scheduler=scheduler,scaler=torch.amp.GradScaler('cpu',enabled=False),
        ema=SimpleNamespace(ema=deepcopy(model),updates=2),stopper=SimpleNamespace(best_epoch=0,best_fitness=.4,possible_stop=False),
        epoch=0,best_fitness=.4,fitness=.4,accumulate=2,dynamic_batches_seen=3,dynamic_optimizer_updates=2,
        dynamic_last_optimizer_batch=1,dynamic_gradient_images={'pending_new_image'},dynamic_warmup_iterations=100,
        args=SimpleNamespace(epochs=3),device=torch.device('cpu'),amp=False)
    context=SimpleNamespace(root=tmp_path,run_id='r1',frozen={'sha256':'a'*64},revision={'revision_id':'r000000'},
                            run=SimpleNamespace(training_budget_snapshot=dict(batches=3,optimizer_steps=2)))
    path,pointer=state.checkpoint(runtime,context)
    expected_gradient=[p.grad.clone() for p in model.parameters()]
    expected_random=(random.random(),np.random.random(),torch.rand(1).item())
    optimizer.step();reference=state.model_sha(model)
    loaded,_=state.load(tmp_path,path)
    with torch.no_grad():
        for p in model.parameters():p.add_(20);p.grad=None
    state.restore(runtime,loaded,context)
    assert runtime.start_epoch==1 and runtime.dynamic_batches_seen==3 and runtime.dynamic_optimizer_updates==2
    assert runtime.dynamic_gradient_images=={'pending_new_image'}
    assert all(torch.equal(p.grad,g) for p,g in zip(model.parameters(),expected_gradient))
    assert (random.random(),np.random.random(),torch.rand(1).item())==expected_random
    optimizer.step();assert state.model_sha(model)==reference


def test_generator_scope_does_not_change_trainer_random_streams():
    torch.manual_seed(8);random.seed(8);np.random.seed(8)
    before=state.rng_state()
    with state.preserve_rng():
        random.random();np.random.rand(10);torch.rand(10)
    after=(random.random(),np.random.rand(),torch.rand(1).item())
    state.restore_rng(before)
    assert after==(random.random(),np.random.rand(),torch.rand(1).item())
