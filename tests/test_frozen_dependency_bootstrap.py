import dependency_bootstrap as bootstrap


def test_frozen_reference_runtime_does_not_offer_pip_install_for_optional_ml(monkeypatch):
    optional=bootstrap.DependencyIssue(bootstrap.DependencySpec('torch','torch','PyTorch',False),'not bundled')
    monkeypatch.setattr(bootstrap.sys,'frozen',True,raising=False)
    monkeypatch.setattr(bootstrap,'probe_runtime_dependencies',lambda *a:[optional])
    monkeypatch.setattr(bootstrap,'_show_tk_dependency_assistant',lambda *a:(_ for _ in ()).throw(AssertionError('EXE is not pip')))
    assert bootstrap.ensure_runtime_dependencies()


def test_frozen_missing_required_library_blocks_without_starting_installer(monkeypatch):
    issue=bootstrap.DependencyIssue(bootstrap.DependencySpec('PIL','Pillow','Pillow',True),'missing DLL')
    monkeypatch.setattr(bootstrap.sys,'frozen',True,raising=False)
    monkeypatch.setattr(bootstrap,'probe_runtime_dependencies',lambda *a:[issue])
    import tkinter.messagebox
    errors=[];monkeypatch.setattr(tkinter.messagebox,'showerror',lambda *a:errors.append(a))
    assert bootstrap.ensure_runtime_dependencies() is False and errors


def test_source_installation_retains_existing_dependency_assistant(monkeypatch):
    issue=bootstrap.DependencyIssue(bootstrap.DependencySpec('torch','torch','PyTorch',False),'missing')
    monkeypatch.setattr(bootstrap.sys,'frozen',False,raising=False)
    monkeypatch.setattr(bootstrap,'probe_runtime_dependencies',lambda *a:[issue])
    calls=[];monkeypatch.setattr(bootstrap,'_show_tk_dependency_assistant',lambda *a:calls.append(a) or True)
    assert bootstrap.ensure_runtime_dependencies() and calls
