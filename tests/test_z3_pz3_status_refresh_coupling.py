from types import SimpleNamespace
from unittest.mock import Mock

from auto_annotation_tool.gui import z3_shared_ui
from auto_annotation_tool.gui.z3_view_models import Step3Pz3DatasetModeViewModel


def test_pz3_dataset_mode_refresh_also_refreshes_status_panel():
    status_refresh = Mock()
    host = SimpleNamespace(
        _get_step3_pz3_dataset_mode_view_model=lambda: Step3Pz3DatasetModeViewModel(),
        _set_inline_status_label_state=Mock(),
        cvat_option2_title_lbl=Mock(), cvat_option2_desc_lbl=Mock(),
        pz3_dataset_action_hint_lbl=Mock(),
        _refresh_pz3_status_panel_ui=status_refresh,
    )
    z3_shared_ui.refresh_pz3_dataset_mode_ui(host)
    status_refresh.assert_called_once_with()
