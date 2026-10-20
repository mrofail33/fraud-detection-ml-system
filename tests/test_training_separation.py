"""A regression guard for train/validation/test separation in the CLI workflow."""
from types import SimpleNamespace
import pandas as pd
from fraud_detection import train
from fraud_detection.data import make_demo_dataset


def test_selection_uses_training_rows_and_evaluates_only_selected_model(tmp_path, monkeypatch):
    frame = make_demo_dataset(n_rows=1000, random_state=42)
    seen = {}
    monkeypatch.setattr(train, 'parse_args', lambda: SimpleNamespace(
        output_dir=str(tmp_path), data_path=None, download_openml=False,
        use_sample=True, random_state=42, max_rows=None, test_size=0.2))
    monkeypatch.setattr(train, 'load_dataset', lambda **kwargs: frame)
    def cv(X, y, **kwargs):
        seen['train_indices'] = set(X.index)
        assert len(X) == 800
        return pd.DataFrame([{'model': 'Random Forest', 'f1_mean': .8}])
    def evaluate(X_train, X_test, y_train, y_test, **kwargs):
        assert set(X_train.index) == seen['train_indices']
        assert not set(X_test.index) & seen['train_indices']
        assert kwargs['model_names'] == ['Random Forest']
        return {'Random Forest': object()}, pd.DataFrame([{
            'model': 'Random Forest', 'f1': .7, 'recall': .7, 'precision': .7, 'roc_auc': .8}])
    monkeypatch.setattr(train, 'cross_validate_models', cv)
    monkeypatch.setattr(train, 'train_and_evaluate_models', evaluate)
    monkeypatch.setattr(train, 'run_eda', lambda df, *args: seen.update(eda_indices=set(df.index)))
    monkeypatch.setattr(train, 'save_model', lambda *args: None)
    monkeypatch.setattr(train, 'get_feature_importance', lambda *args: pd.DataFrame())
    monkeypatch.setattr(train, 'plot_confusion_matrices', lambda *args: None)
    monkeypatch.setattr(train, 'plot_roc_curves', lambda *args: None)
    train.main()
    assert seen['eda_indices'] == seen['train_indices']
    assert (tmp_path / 'training_summary.json').exists()
