import json
import sys
import time
from pathlib import Path


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    report: dict = {'time_utc': _now(), 'root': str(root), 'checks': {}, 'ok': True}

    try:
        from admin_platform.search_infra import SearchEngine

        se = SearchEngine()
        ok = bool(se.ensure_index(str(root)))
        hits = se.search('search_infra', str(root))
        report['checks']['indexing'] = {
            'ok': ok,
            'manifest': str(se.external_manifest),
            'file_index': str(se.external_file_index),
            'code_index': str(se.index_path_file),
            'hit_count': len(hits),
        }
        if not ok:
            report['ok'] = False
    except Exception as e:
        report['checks']['indexing'] = {'ok': False, 'error': str(e)}
        report['ok'] = False

    try:
        from OmniCore.brains import BrainsIntegrationManager

        bm = BrainsIntegrationManager()
        ver = bm.verify_components()
        snap = bm.monitor_snapshot()
        report['checks']['brains'] = {
            'ok': True,
            'verify': ver,
            'alerts': snap.get('alerts', {}),
        }
    except Exception as e:
        report['checks']['brains'] = {'ok': False, 'error': str(e)}
        report['ok'] = False

    try:
        import numpy as np

        from synthetic_intelligence.predictors.enhanced_predictor import EnhancedTFPredictor

        p = EnhancedTFPredictor(models_dir=str(root / 'models'))
        _ = p.load_optimized_model()
        res = p.predict_proba(np.array([[0.6, 0.7, 0.4]]))
        probs = getattr(res, 'probabilities', None)
        ok = probs is not None and hasattr(probs, 'shape') and probs.shape[1] == 3
        report['checks']['predictor'] = {
            'ok': bool(ok),
            'model_version': getattr(res, 'model_version', None),
        }
        if not ok:
            report['ok'] = False
    except Exception as e:
        report['checks']['predictor'] = {'ok': False, 'error': str(e)}
        report['ok'] = False

    try:
        from models import advanced_optimizer as ao

        tf_ok = getattr(ao, 'tf', None) is not None
        opt = ao.AdvancedModelOptimizer(models_dir=str(root / 'models'))
        x, y = opt.generate_synthetic_data(10)
        report['checks']['optimizer'] = {
            'ok': True,
            'tf_available': bool(tf_ok),
            'x_shape': list(getattr(x, 'shape', ())),
            'y_shape': list(getattr(y, 'shape', ())),
        }
    except Exception as e:
        report['checks']['optimizer'] = {'ok': False, 'error': str(e)}

    try:
        import integration.universal_ai_framework as uaf

        report['checks']['universal_framework_import'] = {
            'ok': True,
            'tf_available': bool(getattr(uaf, 'tf', None) is not None),
        }
    except Exception as e:
        report['checks']['universal_framework_import'] = {'ok': False, 'error': str(e)}

    try:
        import unified_optimization_framework as uof

        report['checks']['unified_framework_import'] = {
            'ok': True,
            'tf_available': bool(getattr(uof, 'tf', None) is not None),
        }
    except Exception as e:
        report['checks']['unified_framework_import'] = {'ok': False, 'error': str(e)}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())
