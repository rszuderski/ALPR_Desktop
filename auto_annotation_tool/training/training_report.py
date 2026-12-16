#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generowanie raportu treningu (HTML) + eksport wykresów Ultralytics do folderu runa.

Wynik:
- <run_dir>/plots/  (kopie wykresów z train/)
- <run_dir>/training_report.html (samodzielny HTML z osadzonymi obrazkami)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Dict
from datetime import datetime
import base64
import csv
import mimetypes
import shutil
import json
import hashlib
from html import escape


class TrainingReportGenerator:
    DEFAULT_PLOT_CANDIDATES = [
        "results.png",
        "PR_curve.png",
        "F1_curve.png",
        "P_curve.png",
        "R_curve.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "labels.jpg",
        "labels.png",
    ]

    @staticmethod
    def capture_dataset_report_metadata(dataset_path: Path) -> Dict:
        """Freeze existing composition evidence; never enumerate photographs."""
        evidence = {}
        for name in ('train_composition.json', 'augmentation_manifest.json', 'augmentation_scope.json','procedural_composition.json','pz1_train_composition.json'):
            path = Path(dataset_path) / name
            if not path.is_file():
                continue
            item = dict(path=str(path))
            try:
                raw = path.read_bytes()
                data = json.loads(raw.decode('utf-8-sig'))
                item['sha256'] = hashlib.sha256(raw).hexdigest()
                # Per-file geometry is already retained in its own manifest;
                # the report freezes counts, policy and the exact source SHA.
                item['data'] = {key:data[key] for key in ('schema','policy','counts','stats','train_composition',
                    'source_dataset_dir','source_dataset_id','dataset_id','profile','profile_path','seed',
                    'original_train_classes','final_train_classes','before','after','added','actual','actual_counts','protocol') if key in data}
            except Exception as exc:
                item['read_error'] = str(exc)
            evidence[name] = item
        return evidence

    @staticmethod
    def _to_float(value) -> float | None:
        text = str(value or "").strip().replace(",", ".")
        if not text:
            return None
        try:
            return float(text)
        except Exception:
            return None

    @classmethod
    def _read_results_csv(cls, csv_path: Path) -> List[Dict[str, str]]:
        if not csv_path.exists() or not csv_path.is_file():
            return []
        rows: List[Dict[str, str]] = []
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    if isinstance(row, dict):
                        rows.append({str(k or "").strip(): str(v or "").strip() for k, v in row.items()})
        except Exception:
            return []
        return rows

    @classmethod
    def _draw_csv_line_chart_matplotlib(
        cls,
        rows: List[Dict[str, str]],
        out_path: Path,
        *,
        title: str,
        series_specs: List[tuple[str, tuple[str, ...], str]],
        parameter_legend: List[str] | None = None,
        width: int = 1800,
        height: int = 1050,
    ) -> Path | None:
        if not rows:
            return None
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
        except Exception:
            return None

        epochs: list[float] = []
        for idx, row in enumerate(rows):
            epoch = cls._to_float(row.get("epoch") or row.get("Epoch"))
            epochs.append(epoch if epoch is not None else float(idx + 1))

        series: list[tuple[str, list[float], list[float], str]] = []
        for label, keys, color in series_specs:
            xs: list[float] = []
            ys: list[float] = []
            for epoch, row in zip(epochs, rows):
                value = None
                for key in keys:
                    value = cls._to_float(row.get(key))
                    if value is not None:
                        break
                if value is not None:
                    xs.append(float(epoch))
                    ys.append(float(value))
            if xs and ys:
                series.append((label, xs, ys, color))
        if not series:
            return None

        dpi = 180
        fig_w = max(8.0, float(width) / dpi)
        fig_h = max(5.0, float(height) / dpi)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
        fig.patch.set_facecolor("#17212b")
        ax.set_facecolor("#1f2933")
        fig.subplots_adjust(
            left=0.08,
            right=0.98,
            top=0.88,
            bottom=0.34 if parameter_legend else 0.23,
        )

        for label, xs, ys, color in series:
            ax.plot(xs, ys, label=label, color=color, linewidth=2.4, marker="o", markersize=3.8)

        ax.set_title(title, color="#e5e7eb", fontsize=15, fontweight="bold", pad=16)
        ax.set_xlabel("Epoka", color="#cbd5e1", fontsize=11)
        ax.set_ylabel("Wartość", color="#cbd5e1", fontsize=11)
        ax.grid(True, color="#334155", linewidth=0.8, alpha=0.65)
        ax.tick_params(colors="#cbd5e1", labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#8fd19e")
            spine.set_linewidth(1.2)

        legend = ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.11),
            ncol=min(4, max(1, len(series))),
            frameon=True,
            fontsize=9,
        )
        legend.get_frame().set_facecolor("#1f2933")
        legend.get_frame().set_edgecolor("#334155")
        for text in legend.get_texts():
            text.set_color("#e5e7eb")

        if parameter_legend:
            fig.text(
                0.02,
                0.055,
                "Legenda parametrów\n" + "\n".join(f"• {line}" for line in parameter_legend),
                color="#dbeafe",
                fontsize=8.8,
                va="bottom",
                ha="left",
                linespacing=1.32,
                bbox={
                    "boxstyle": "round,pad=0.65,rounding_size=0.12",
                    "facecolor": "#111827",
                    "edgecolor": "#4ade80",
                    "linewidth": 1.05,
                    "alpha": 0.96,
                },
            )

        fig.text(
            0.01,
            0.01,
            "Czytelny wykres wygenerowany przez aplikację z results.csv. Surowe wykresy Ultralytics pozostają w folderze runu.",
            color="#94a3b8",
            fontsize=9,
        )
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)
            return out_path
        except Exception:
            try:
                plt.close(fig)
            except Exception:
                pass
            return None

    @classmethod
    def _draw_csv_line_chart(
        cls,
        rows: List[Dict[str, str]],
        out_path: Path,
        *,
        title: str,
        series_specs: List[tuple[str, tuple[str, ...], str]],
        width: int = 1400,
        height: int = 820,
    ) -> Path | None:
        try:
            from PIL import Image, ImageDraw, ImageFont
        except Exception:
            return None

        if not rows:
            return None

        epochs: list[float] = []
        for idx, row in enumerate(rows):
            epoch = cls._to_float(row.get("epoch") or row.get("Epoch"))
            epochs.append(epoch if epoch is not None else float(idx + 1))

        series: list[tuple[str, list[tuple[float, float]], str]] = []
        for label, keys, color in series_specs:
            points: list[tuple[float, float]] = []
            for epoch, row in zip(epochs, rows):
                value = None
                for key in keys:
                    value = cls._to_float(row.get(key))
                    if value is not None:
                        break
                if value is not None:
                    points.append((float(epoch), float(value)))
            if points:
                series.append((label, points, color))

        if not series:
            return None

        all_x = [x for _label, points, _color in series for x, _y in points]
        all_y = [y for _label, points, _color in series for _x, y in points]
        if not all_x or not all_y:
            return None

        min_x = min(all_x)
        max_x = max(all_x)
        min_y = min(all_y)
        max_y = max(all_y)
        if min_x == max_x:
            min_x -= 0.5
            max_x += 0.5
        if min_y == max_y:
            pad = max(0.05, abs(min_y) * 0.1)
            min_y -= pad
            max_y += pad
        y_pad = max(0.0001, (max_y - min_y) * 0.08)
        min_y -= y_pad
        max_y += y_pad

        bg = "#17212b"
        panel = "#1f2933"
        grid = "#334155"
        axis = "#8fd19e"
        text = "#e5e7eb"
        muted = "#94a3b8"

        image = Image.new("RGB", (int(width), int(height)), bg)
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()

        left = 92
        right = 42
        top = 74
        bottom = 84
        chart_w = width - left - right
        chart_h = height - top - bottom

        draw.rectangle((left, top, width - right, height - bottom), fill=panel, outline=grid, width=1)
        draw.text((left, 28), title, fill=text, font=font)
        draw.text((left, 50), "Awaryjny wykres z results.csv, gdy Ultralytics nie zapisał własnego PNG.", fill=muted, font=font)

        def px(x_value: float) -> float:
            return left + ((x_value - min_x) / (max_x - min_x)) * chart_w

        def py(y_value: float) -> float:
            return top + (1.0 - ((y_value - min_y) / (max_y - min_y))) * chart_h

        for i in range(6):
            ratio = i / 5
            y = top + ratio * chart_h
            value = max_y - ratio * (max_y - min_y)
            draw.line((left, y, width - right, y), fill=grid, width=1)
            draw.text((12, y - 7), f"{value:.4g}", fill=muted, font=font)

        for i in range(6):
            ratio = i / 5
            x = left + ratio * chart_w
            value = min_x + ratio * (max_x - min_x)
            draw.line((x, top, x, height - bottom), fill="#263544", width=1)
            draw.text((x - 14, height - bottom + 12), f"{value:.0f}", fill=muted, font=font)

        draw.line((left, height - bottom, width - right, height - bottom), fill=axis, width=2)
        draw.line((left, top, left, height - bottom), fill=axis, width=2)
        draw.text((width // 2 - 24, height - 34), "epoka", fill=muted, font=font)

        legend_x = left
        legend_y = height - 58
        for label, points, color in series:
            rendered = [(px(x), py(y)) for x, y in points]
            if len(rendered) == 1:
                x, y = rendered[0]
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=color)
            else:
                draw.line(rendered, fill=color, width=3, joint="curve")
                for x, y in rendered:
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline=color)

            draw.rectangle((legend_x, legend_y + 4, legend_x + 14, legend_y + 14), fill=color)
            draw.text((legend_x + 20, legend_y), label, fill=text, font=font)
            legend_x += max(130, 8 * len(label) + 46)
            if legend_x > width - 240:
                legend_x = left
                legend_y += 18

        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)
            return out_path
        except Exception:
            return None

    @classmethod
    def generate_csv_charts(cls, train_dir: Path, out_dir: Path) -> List[Path]:
        rows = cls._read_results_csv(Path(train_dir) / "results.csv")
        if not rows:
            return []

        out_dir.mkdir(parents=True, exist_ok=True)
        chart_specs = [
            (
                "results_metrics_from_csv.png",
                "Metryki walidacyjne z results.csv",
                [
                    ("precision(B)", ("metrics/precision(B)", "precision", "box_precision"), "#60a5fa"),
                    ("recall(B)", ("metrics/recall(B)", "recall", "box_recall"), "#34d399"),
                    ("mAP50(B)", ("metrics/mAP50(B)", "metrics/mAP50", "map50", "box_map50"), "#fbbf24"),
                    ("mAP50-95(B)", ("metrics/mAP50-95(B)", "metrics/mAP50-95", "map50_95", "box_map50_95"), "#f87171"),
                    ("precision(P)", ("metrics/precision(P)", "pose_precision"), "#a78bfa"),
                    ("recall(P)", ("metrics/recall(P)", "pose_recall"), "#2dd4bf"),
                    ("mAP50(P)", ("metrics/mAP50(P)", "pose_map50"), "#fb7185"),
                    ("mAP50-95(P)", ("metrics/mAP50-95(P)", "pose_map50_95"), "#c084fc"),
                ],
                [
                    "B = ramki obiektów; P = punkty/narożniki w modelu pose.",
                    "precision = jaki odsetek predykcji był trafny; recall = ile obiektów z etykiet model odnalazł.",
                    "mAP50 = łagodniejsza ocena trafienia przy IoU 0.50; mAP50-95 = surowsza, główna miara jakości.",
                    "Dla decyzji projektowej patrz przede wszystkim na stabilny trend mAP50-95 oraz brak spadku recall.",
                ],
            ),
            (
                "train_val_losses_from_csv.png",
                "Straty treningowe i walidacyjne z results.csv",
                [
                    ("train box", ("train/box_loss",), "#60a5fa"),
                    ("train cls", ("train/cls_loss",), "#34d399"),
                    ("train dfl", ("train/dfl_loss",), "#fbbf24"),
                    ("train pose", ("train/pose_loss",), "#a78bfa"),
                    ("val box", ("val/box_loss",), "#f87171"),
                    ("val cls", ("val/cls_loss",), "#fb7185"),
                    ("val dfl", ("val/dfl_loss",), "#2dd4bf"),
                    ("val pose", ("val/pose_loss",), "#c084fc"),
                ],
                [
                    "train = błąd na danych treningowych; val = błąd na danych walidacyjnych.",
                    "box = położenie ramki; cls = klasa; dfl = granice ramki; pose = punkty/narożniki.",
                    "Niżej zwykle znaczy lepiej. Rosnący val przy malejącym train sugeruje przeuczenie.",
                    "Nagłe skoki loss warto zestawić z RAM/VRAM i zmianami learning rate.",
                ],
            ),
            (
                "train_learning_rate_from_csv.png",
                "Learning rate z results.csv",
                [
                    ("lr/pg0", ("lr/pg0",), "#60a5fa"),
                    ("lr/pg1", ("lr/pg1",), "#34d399"),
                    ("lr/pg2", ("lr/pg2",), "#fbbf24"),
                ],
                [
                    "lr = współczynnik uczenia; pg0/pg1/pg2 = grupy parametrów optymalizatora.",
                    "To harmonogram treningu, a nie bezpośrednia jakość modelu.",
                    "Zmiany learning rate pomagają wyjaśnić tempo poprawy metryk albo nagłe skoki loss.",
                ],
            ),
        ]

        generated: List[Path] = []
        for filename, title, specs, parameter_legend in chart_specs:
            rendered = cls._draw_csv_line_chart_matplotlib(
                rows,
                out_dir / filename,
                title=title,
                series_specs=specs,
                parameter_legend=parameter_legend,
            )
            if rendered is None:
                rendered = cls._draw_csv_line_chart(rows, out_dir / filename, title=title, series_specs=specs)
            if rendered is not None:
                generated.append(rendered)
        return generated

    @staticmethod
    def _img_to_data_uri(img_path: Path) -> str:
        mime, _ = mimetypes.guess_type(str(img_path))
        if not mime:
            mime = "image/png"
        data = img_path.read_bytes()
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:{mime};base64,{b64}"

    @classmethod
    def find_plots(cls, directory: Path) -> List[Path]:
        """Wyszukuje wykresy w katalogu (train/ albo plots/)."""
        if not directory.exists():
            return []

        found: List[Path] = []

        for name in cls.DEFAULT_PLOT_CANDIDATES:
            p = directory / name
            if p.exists() and p.is_file():
                found.append(p)

        already = {p.name for p in found}
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            for p in sorted(directory.glob(ext)):
                if p.is_file() and p.name not in already:
                    found.append(p)

        return found

    @classmethod
    def export_plots(cls, train_dir: Path, run_dir: Path) -> Path:
        """
        Kopiuje wykresy z train/ do run_dir/plots/.
        Zwraca ścieżkę do run_dir/plots.
        """
        plots = cls.find_plots(train_dir)
        out_dir = run_dir / "plots"
        out_dir.mkdir(parents=True, exist_ok=True)

        for p in plots:
            dst = out_dir / p.name
            try:
                shutil.copy2(p, dst)
            except Exception:
                try:
                    shutil.copy(p, dst)
                except Exception:
                    pass

        cls.generate_csv_charts(train_dir, out_dir)
        return out_dir

    @classmethod
    def report_payload(cls, run_dict: Dict) -> Dict:
        """Read only this run's saved evidence. Never consult GUI or library defaults."""
        run = json.loads(json.dumps(run_dict, ensure_ascii=False, default=str))
        # Report locations are assigned after automatic finalization; they are
        # not training settings and must not make the snapshot self-referential.
        run.pop('report_html', None)
        run.pop('plots_dir', None)
        result = dict(schema='alpr.training_report.v2', run=run, sources={})
        directory = Path(run['output_dir']) if run.get('output_dir') else None
        candidates = {'args_yaml': directory / 'train/args.yaml' if directory else None,
                      'results_csv': directory / 'train/results.csv' if directory else None,
                      'resource_report': Path(run['resource_report']) if run.get('resource_report') else directory / 'resource_report.json' if directory else None}
        for key, path in candidates.items():
            item = dict(path=str(path) if path else '', available=False)
            if path and path.is_file():
                try:
                    raw = path.read_bytes()
                    item.update(available=True, sha256=hashlib.sha256(raw).hexdigest())
                    text = raw.decode('utf-8-sig')
                    if key == 'args_yaml':
                        import yaml
                        item['data'] = yaml.safe_load(text)
                    elif key == 'resource_report':
                        item['data'] = json.loads(text)
                    else:
                        item['data'] = cls._read_results_csv(path)
                except Exception as exc:
                    item['read_error'] = str(exc)
            result['sources'][key] = item
        if ((run.get('training_protocol_requested') or {}).get('dynamic_mz') or {}).get('policy',{}).get('enabled'):
            from .dynamic_mz_history import load,DYNAMIC_VIEW_VERSION
            result['dynamic_mz_view_version']=DYNAMIC_VIEW_VERSION
            try:result['dynamic_mz']=load(run)
            except Exception as exc:result['dynamic_mz_read_error']=str(exc)
        return result

    @classmethod
    def parameter_rows(cls, payload: Dict) -> List[Dict]:
        """The three columns preserve evidence levels, including absent values."""
        run = payload['run']
        snapshot = run.get('training_protocol_snapshot') or {}
        requested = run.get('training_protocol_requested') or snapshot.get('requested') or {}
        resolved = snapshot.get('resolved_arguments_full') or snapshot.get('resolved_arguments') or {}
        actual = snapshot.get('trainer_arguments_full') or (snapshot.get('actual')
            if snapshot.get('capture_source') == 'ultralytics_pretrain_runtime' else {}) or {}
        saved = payload['sources']['args_yaml'].get('data') or {}
        if not isinstance(saved, dict):
            saved = {}
        required = ('epochs','batch','imgsz','lr0','patience','optimizer','lrf','momentum','weight_decay',
            'warmup_epochs','warmup_momentum','warmup_bias_lr','cos_lr','nbs','amp','cache','workers','seed','device','plots',
            'fliplr','flipud','degrees','translate','scale','shear','perspective','hsv_h','hsv_s','hsv_v','bgr',
            'mosaic','mixup','cutmix','close_mosaic','multi_scale','augmentations','copy_paste','erasing','auto_augment')
        metadata = {'online_augmentation','schema','ui_fine_tune_protocol'}
        keys = list(dict.fromkeys([*required, *(k for mapping in (requested,resolved,actual,saved) for k in mapping if k not in metadata)]))
        rows = []
        for key in keys:
            row = dict(parameter=key, requested=requested.get(key), resolved=resolved.get(key), actual=actual.get(key),
                available={level:key in mapping for level,mapping in [('requested',requested),('resolved',resolved),('actual',actual)]}, notes=[])
            if key in (snapshot.get('differences') or {}):
                row['notes'].append(snapshot.get('deviation_reason') or 'Różnica zapisana w snapshotach trenera.')
            if key == 'optimizer' and requested.get(key) == 'auto':
                row['notes'].append('Wybór automatyczny biblioteki; rzeczywista klasa i LR grup są raportowane osobno.')
            if key in ('fliplr','flipud') and requested.get('online_augmentation'):
                row['notes'].append('Ochrona ALPR: nowe MT/MZ nie odbijają znaków/narożników.')
            if key in ('copy_paste','erasing','auto_augment') and run.get('training_target') in ('char','plate'):
                row['notes'].append('Zastosowanie N/D: Copy-Paste wymaga masek; erasing/auto_augment dotyczą klasyfikacji. Wartości zapisane przez bibliotekę pozostają jawne.')
            if key in saved and key not in actual:
                row['notes'].append('Zapis args.yaml: '+cls._canonical_json(saved[key])+'; brak potwierdzenia po inicjalizacji.')
            if not any(row['available'].values()):
                row['notes'].append('Brak zapisu tych poziomów konfiguracji; nie użyto współczesnych domyślnych wartości.')
            rows.append(row)
        return rows

    @staticmethod
    def _canonical_json(value) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, default=str)

    @classmethod
    def openable_report(cls, run_dict: Dict, cache_dir: Path) -> Path:
        """Reuse a saved full report, or derive a separate immutable report copy."""
        saved = str(run_dict.get('report_html') or '')
        dynamic=((run_dict.get('training_protocol_requested') or {}).get('dynamic_mz') or {}).get('policy',{}).get('enabled')
        if dynamic:
            from .dynamic_mz_history import DYNAMIC_VIEW_VERSION
        full_saved=False
        native = Path(saved) if saved else Path(run_dict['output_dir']) / 'training_report.html' if run_dict.get('output_dir') else None
        if native and native.is_file():
            with native.open('r', encoding='utf-8') as stream:
                header=stream.read(1024)
                full_saved='data-alpr-report-schema="alpr.training_report.v2"' in header
                if full_saved and (not dynamic or f'data-alpr-dynamic-view="{DYNAMIC_VIEW_VERSION}"' in header):
                    return native
        payload = cls.report_payload(run_dict)
        if full_saved and not payload.get('dynamic_mz'):
            # Missing local evidence must not replace a complete saved report
            # with a newly rendered, less complete version.
            return native
        fingerprint = hashlib.sha256(cls._canonical_json(payload).encode('utf-8')).hexdigest()
        destination = Path(cache_dir) / fingerprint / 'training_report.html'
        if not destination.exists():
            directory = Path(run_dict['output_dir']) if run_dict.get('output_dir') else destination.parent
            plots = directory / 'plots'
            if not cls.find_plots(plots):
                plots = directory / 'train'
            cls.generate_html(run_dict, destination, plots, _payload=payload)
        return destination

    @staticmethod
    def save_copy(report: Path, destination: Path) -> Path:
        """Save the same self-contained bytes, without recomputing a recipe."""
        destination = Path(destination)
        if Path(report).resolve() != destination.resolve():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(report, destination)
        return destination

    @classmethod
    def generate_html(
        cls,
        run_dict: Dict,
        output_path: Path,
        plots_source_dir: Path,
        extra_info: Optional[Dict] = None,
        *, _payload: Optional[Dict] = None,
    ) -> Path:
        """Generate a complete, portable snapshot of persisted training evidence."""
        payload = _payload if _payload is not None else cls.report_payload(run_dict)
        run_dict = payload['run']
        plots = cls.find_plots(plots_source_dir)
        extra_info = extra_info or {}
        has_metric_evidence = bool(run_dict.get('metrics_history') or payload['sources']['results_csv'].get('data'))

        meta_rows = ""
        for k in [
            "id", "name", "status", "dataset_path", "base_model",
            "training_target", "epochs", "batch_size", "img_size", "device", "lr0",
            "current_epoch", "best_map50", "best_map50_95",
            "started_at", "finished_at", "paused_at",
            "best_weights", "last_weights", "error_message",
        ]:
            v = run_dict.get(k)
            if k in ('best_map50', 'best_map50_95') and not has_metric_evidence:
                v = 'N/D — brak zapisu pomiaru metryk; domyślne zero historii nie jest wynikiem.'
            if v not in (None, "", []):
                meta_rows += f"<tr><td>{escape(k)}</td><td>{escape(str(v))}</td></tr>"

        extra_rows = ""
        for k, v in extra_info.items():
            extra_rows += f"<tr><td>{escape(str(k))}</td><td>{escape(str(v))}</td></tr>"

        def table(value):
            if value is None or value == {} or value == [] or value == '':
                return '<p class="missing">N/D — brak zapisu w dowodach tego treningu.</p>'
            if not isinstance(value, dict):
                return '<pre>' + escape(cls._canonical_json(value)) + '</pre>'
            return '<table>' + ''.join('<tr><th>' + escape(str(k)) + '</th><td>' +
                ('<pre>' + escape(cls._canonical_json(v)) + '</pre>' if isinstance(v, (dict, list)) else
                 'null (wartość zapisana)' if v is None else 'puste (wartość zapisana)' if v == '' else escape(str(v))) + '</td></tr>'
                for k, v in sorted(value.items(),key=lambda item:str(item[0]))) + '</table>'

        snapshot = run_dict.get('training_protocol_snapshot') or {}
        from .dynamic_mz_history import html as dynamic_html
        dynamic_section=dynamic_html(payload.get('dynamic_mz'))
        if payload.get('dynamic_mz_read_error'):dynamic_section='<p class="missing">Nie można odczytać historii dodatków: '+escape(payload['dynamic_mz_read_error'])+'</p>'
        runtime = snapshot.get('augmentation_runtime') or {}
        requested = run_dict.get('training_protocol_requested') or {}
        parameter_rows = cls.parameter_rows(payload)
        def display_value(row, level):
            if not row['available'][level]:
                return '<span class="missing">N/D — brak zapisu</span>'
            return escape(cls._canonical_json(row[level]))
        comparison = '<table class="parameters"><tr><th>Parametr</th><th>Zadana</th><th>Rozstrzygnięta</th><th>Rzeczywiście zastosowana</th><th>Uwagi / źródło różnicy</th></tr>'
        for row in parameter_rows:
            comparison += '<tr><td>'+escape(row['parameter'])+'</td>'+''.join('<td><pre>'+display_value(row,level)+'</pre></td>' for level in ('requested','resolved','actual'))+'<td>'+escape(' '.join(row['notes']))+'</td></tr>'
        comparison += '</table>'
        dataset = run_dict.get('training_dataset_snapshot') or {}
        dataset_summary = {k:dataset[k] for k in ('dataset_id','name','target','manifest_sha256','split_sha256',
            'train_images','val_images','test_images','offline_augmentation_train_added','split_seed','snapshot_source','captured_at') if k in dataset}
        for key in ('train_composition','composition_policy','train_original_images','train_synthetic_images'):
            if key in dataset:dataset_summary[key]=dataset[key]
        composition = ((dataset.get('report_metadata') or {}).get('train_composition.json') or {}).get('data') or {}
        if composition:
            dataset_summary['Polityka składu PZ1'] = composition.get('policy', 'N/D — brak zapisu')
            dataset_summary['Liczebności z train_composition.json'] = composition.get('counts', 'N/D — brak zapisu')
        model_id = None
        if run_dict.get('best_weights') or run_dict.get('last_weights'):
            from ..gui.model_display import build_model_display_ref
            model_id = build_model_display_ref(run=run_dict, target_hint=run_dict.get('training_target')).id
        identification = dict(run_id=run_dict.get('id'), model_id=model_id or 'N/D — brak zapisanego modelu wynikowego', target=run_dict.get('training_target'),
            mode=run_dict.get('lineage_mode'), experiment_id=run_dict.get('experiment_id'),
            planned_epochs=run_dict.get('epochs'), completed_epochs=run_dict.get('current_epoch'))
        sections = [
            ('Konfiguracja żądana', requested),
            ('Argumenty rozstrzygnięte przed startem', snapshot.get('resolved_arguments_full') or snapshot.get('resolved_arguments')),
            ('Argumenty odczytane po inicjalizacji trenera', snapshot.get('trainer_arguments_full') or
             (snapshot.get('actual') if snapshot.get('capture_source') == 'ultralytics_pretrain_runtime' else None)),
            ('Rzeczywisty optymalizator i LR grup parametrów', runtime.get('optimizer')),
            ('Wersje bibliotek i tożsamość implementacji', runtime.get('versions') or (requested.get('online_augmentation') or {})),
            ('Środowisko odczytane podczas inicjalizacji', snapshot.get('execution_environment')),
            ('Kontrola przed uruchomieniem', snapshot.get('preflight')),
            ('Odstępstwa i polityka pamięci', {k:snapshot[k] for k in
                ('capture_source','differences','deviation_reason','failure_reason','memory_fallback_required','strict_experiment','comparable') if k in snapshot}),
            ('Budżet zadany', run_dict.get('training_budget')),
            ('Wykonanie: batche i rzeczywiste aktualizacje optymalizatora', run_dict.get('training_budget_snapshot')),
            ('Rodowód i model rodzicielski', {k:v for k,v in run_dict.items() if k.startswith('parent_') or k=='lineage_mode'}),
            ('Zamrożone dane wejściowe', run_dict.get('training_dataset_input_snapshot')),
            ('Dataset, podział i liczebności', run_dict.get('training_dataset_snapshot')),
            ('Przygotowanie datasetu i syntetyki PZ1', run_dict.get('dataset_preparation')),
            ('Zamrożone manifesty składu i augmentacji offline', dataset.get('report_metadata')),
            ('Checkpoint wejściowy', run_dict.get('input_checkpoint_snapshot')),
            ('Checkpointy wynikowe', run_dict.get('output_checkpoint_snapshot')),
            ('Historia zmian augmentacji podczas treningu', snapshot.get('augmentation_events')),
            ('Receptura wznowienia', snapshot.get('resume_recipe')),
        ]
        config_html = ''.join(f'<details><summary>{escape(title)}</summary>{table(value)}</details>' for title,value in sections)
        pipelines = ''
        for split, pipeline in (runtime.get('pipelines') or {}).items():
            pipelines += f'<h3>{escape(split)}</h3><table><tr><th>Transformacja / położenie</th><th>Parametry</th><th>Losowość</th></tr>'
            for node in pipeline.get('transforms', []):
                state = node.get('random_active')
                activity = 'Aktywna probabilistycznie' if state is True else 'Wyłączona / deterministyczna' if state is False else 'N/D — niepotwierdzona'
                pipelines += '<tr><td>' + escape(str(node.get('path',''))+' '+str(node.get('name',''))) + '</td><td><pre>' + escape(cls._canonical_json(node)) + '</pre></td><td>' + activity + '</td></tr>'
            pipelines += '</table>'
        if not pipelines:
            pipelines = '<p class="missing">N/D — nie zapisano rzeczywiście zbudowanych transformacji. Same args.yaml nie potwierdzają ich wykonania.</p>'
        sources_html = ''.join(f'<details><summary>{escape(key)} — {"zapis dostępny" if item.get("available") else "brak pliku"}</summary>{table(item)}</details>' for key,item in payload['sources'].items())
        frozen_json = cls._canonical_json(payload)
        frozen_sha = hashlib.sha256(frozen_json.encode('utf-8')).hexdigest()
        closed = run_dict.get('status') in ('completed','failed','cancelled')
        evidence_note = ('Zapis zakończonego przebiegu.' if closed else 'Zapis częściowy — przebieg nie ma statusu końcowego.')
        if run_dict.get('status') == 'blocked':
            evidence_note = 'ZABLOKOWANE PRZED STARTEM. To rozliczenie planowanej próby; nie uruchomiono uczenia ani nie utworzono modelu.'
            evidence_note += ' '+str(run_dict.get('error_message') or '')
        if snapshot.get('evidence_scope') == 'TECHNICAL_FIXTURE_NO_TRAINING':
            evidence_note = 'FIKSTURA TECHNICZNA RAPORTOWANIA — wartości służą wyłącznie testowi zapisu i odczytu. Nie wykonano uczenia; nie jest to wynik MT/MZ. '+evidence_note
        if not runtime:
            evidence_note += ' Brak historycznego potwierdzenia pipeline; nie uzupełniono go aktualnymi ustawieniami.'

        images_html = ""
        if plots:
            for p in plots:
                try:
                    uri = cls._img_to_data_uri(p)
                    images_html += f"""
                    <div class="card">
                      <div class="title">{escape(p.name)}</div>
                      <img src="{uri}" />
                    </div>
                    """
                except Exception as e:
                    images_html += f"<p>Nie udało się osadzić {escape(p.name)}: {escape(str(e))}</p>"
        else:
            images_html = '<p class="missing">N/D — w zapisanych artefaktach tego treningu nie znaleziono wykresów.</p>'

        html = f"""<!doctype html>
<html lang="pl" data-alpr-report-schema="alpr.training_report.v2" data-alpr-dynamic-view="{escape(str(payload.get('dynamic_mz_view_version','')))}">
<head>
  <meta charset="utf-8"/>
  <title>Raport treningu — {escape(str(run_dict.get('name','run')))}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 16px; }}
    h1 {{ margin: 0 0 8px 0; }}
    .sub {{ color: #555; margin-bottom: 16px; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 16px; }}
    td {{ border: 1px solid #ddd; padding: 6px 8px; vertical-align: top; }}
    th {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; vertical-align: top; width: 28%; }}
    .parameters th {{ width: auto; }}
    .parameters {{ table-layout: fixed; }}
    .parameters th:nth-child(1) {{ width: 18%; }}
    .parameters th:nth-child(2), .parameters th:nth-child(3) {{ width: 15%; }}
    .parameters th:nth-child(4) {{ width: 18%; }}
    .parameters th:nth-child(5) {{ width: 34%; }}
    .metadata td:first-child {{ width: 22%; }}
    td,th {{ overflow-wrap: anywhere; }}
    pre {{ white-space: pre-wrap; overflow-wrap: anywhere; margin: 0; font-size: 12px; }}
    details {{ margin: 12px 0; }} summary {{ font-weight: bold; cursor: pointer; margin-bottom: 8px; }}
    .missing {{ color: #805600; }} .note {{ padding: 12px; background: #eef4ed; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    .card {{ border: 1px solid #ddd; border-radius: 8px; padding: 10px; }}
    .title {{ font-weight: bold; margin-bottom: 8px; }}
    img {{ width: 100%; height: auto; border: 1px solid #eee; }}
    @media (max-width: 1000px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <h1>Raport treningu</h1>
  <div class="sub">Przebieg: {escape(str(run_dict.get('id','N/D')))} · ostatni zapis czasu: {escape(str(run_dict.get('finished_at') or run_dict.get('paused_at') or run_dict.get('started_at') or run_dict.get('created_at') or 'N/D'))}</div>
  <p class="note">{escape(evidence_note)} Raport korzysta z zapisanego przebiegu i jego artefaktów; bieżące ustawienia formularza nie są źródłem danych. Augmentacja PZ2 jest odrębna od syntetyków przygotowanych w PZ1.</p>

  <h2>Metadane</h2>
  <table class="metadata">
    {meta_rows}
    {extra_rows}
  </table>

  <h2>Pełna konfiguracja i wykonanie</h2>
  {table(identification)}
  {comparison}
  <h2>Materiał zapisany przy treningu</h2>
  {table(dataset_summary)}
  {dynamic_section}
  <p>To dane zapisanego zbioru, bez ponownego skanowania. Brak rozdzielenia oryginałów i syntetyków w historycznym zapisie pozostaje N/D; sama nazwa datasetu go nie dowodzi.</p>
  {config_html}
  <h2>Potwierdzony pipeline transformacji</h2>
  <p>Obecność transformacji przy p=0 nie oznacza jej wykonania. Aktywność probabilistyczna nie dowodzi zastosowania do każdej próbki. Brak zapisu pozostaje N/D.</p>
  {pipelines}
  <h2>Źródłowe argumenty, wyniki i zasoby</h2>
  <p>args.yaml opisuje argumenty zapisane przez bibliotekę; potwierdzenie transformacji i optymalizatora znajduje się powyżej.</p>
  {sources_html}
  <details><summary>Pełny zapis historii użyty w raporcie</summary><pre>{escape(cls._canonical_json(run_dict))}</pre></details>
  <p>SHA-256 zapisu danych raportu: <code>{frozen_sha}</code></p>
  <script id="alpr-training-report-data" type="application/json">{frozen_json.replace('<', chr(92)+'u003c')}</script>

  <h2>Wykresy (Ultralytics)</h2>
  <div class="grid">
    {images_html}
  </div>
</body>
</html>
"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")
        return output_path
