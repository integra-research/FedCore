"""Run outside the source checkout after installing its sdist-built wheel.

python -I /checkout/docs/quantization_graph/verify_installed.py /install-target
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

CHECKOUT = Path(__file__).resolve().parents[2]


def verify_sources(checkout, target):
    """Compare the actual package against the current tree, before executing it."""
    package = checkout / 'fedcore'
    files = sorted((package / 'algorithm/quantization').glob('*.py'))
    files.extend(package / path for path in (
        'tools/registry/checkpoint_manager.py',
        'algorithm/low_rank/compression_graph.py',
        'algorithm/low_rank/allocation.py',
        'algorithm/low_rank/grammar_search.py',
        'experiments/quantization_graph_reference.py',
    ))
    hashes = {}
    for source in files:
        name = source.relative_to(checkout)
        installed = (target / name).resolve()
        if not installed.is_relative_to(target) or installed == source.resolve():
            raise ValueError(f'Expected a separate installed module for {name}')
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if hashlib.sha256(installed.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Installed source differs from checkout: {name}')
        hashes[name.as_posix()] = digest
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path, nargs='?', default=CHECKOUT / 'build/quantization_install_target_final')
    parser.add_argument('--sources-only', action='store_true', help='Compare bytes without importing or training models')
    args = parser.parse_args()
    target = args.target.resolve()
    if Path.cwd().resolve().is_relative_to(CHECKOUT):
        raise ValueError('Run the verification outside the checkout')
    hashes = verify_sources(CHECKOUT, target)
    if args.sources_only:
        print(json.dumps({'status': 'passed', 'profile': 'sources-only', 'source_hashes': hashes}))
        return

    os.environ.pop('PYTHONPATH', None)
    os.environ['FEDCORE_MODEL_REGISTRY_PATH'] = str(CHECKOUT / 'build/installed_registry')
    sys.path.insert(0, str(target))
    import fedcore
    import torch

    if not Path(fedcore.__file__).resolve().is_relative_to(target):
        raise ValueError('fedcore was loaded from outside the installation')
    from fedcore.experiments.quantization_graph_reference import run_reference
    started = time.perf_counter()
    example = run_reference(training=True, search=True)
    loaded = {name: module for name, module in sys.modules.items()
              if name == 'fedcore' or name.startswith('fedcore.')}
    for name, module in loaded.items():
        path = getattr(module, '__file__', None)
        if path and not Path(path).resolve().is_relative_to(target):
            raise ValueError(f'Unexpected module location for {name}')
    report = {
        'status': 'passed', 'profile': 'sdist -> wheel -> isolated install-target -> outside-checkout CPU execution',
        'assertions': {'cwd_outside_checkout': True, 'source_pythonpath_absent': True,
                       'fedcore_file_under_install_target': True, 'all_loaded_fedcore_modules_under_install_target': True,
                       'installed_sources_match_checkout': True},
        'python': sys.version.split()[0], 'torch': torch.__version__, 'fedcore_version': fedcore.__version__,
        'loaded_fedcore_module_count': len(loaded), 'wall_seconds': time.perf_counter() - started,
        'example': example, 'source_hashes': hashes,
    }
    output = CHECKOUT / 'build/quantization-installed-package.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'passed', 'outside_checkout': True, 'module': str(Path(fedcore.__file__).resolve()),
                      'report': str(output)}))


if __name__ == '__main__':
    main()
