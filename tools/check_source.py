"""Dependency-free static checks. Does not import or execute project modules."""
import ast
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote


def check(root):
    root = Path(root).resolve()
    sources = sorted(root.rglob('*.py'))
    errors = []
    trees = {}
    external = {'torch', 'numpy', 'PIL', 'tifffile', 'mamba_ssm'}
    local = {p.stem for p in root.glob('*.py')} | {'resmamba'}
    for source in sources:
        relative = source.relative_to(root).as_posix()
        try:
            trees[relative] = ast.parse(source.read_text(encoding='utf-8-sig'), filename=relative)
        except SyntaxError as exc:
            errors.append(f'Python syntax: {relative}: {exc}')
            continue
        for node in ast.walk(trees[relative]):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = source.parent
                for _ in range(node.level-1):
                    base = base.parent
                path = base.joinpath(*(node.module or '').split('.'))
                if node.module and not path.with_suffix('.py').is_file() and not (path/'__init__.py').is_file():
                    errors.append(f'Missing relative import: {relative}: {node.module}')
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or '']
                for name in names:
                    top = name.split('.')[0]
                    if top in local:
                        path = root.joinpath(*name.split('.'))
                        if not path.with_suffix('.py').is_file() and not (path/'__init__.py').is_file():
                            errors.append(f'Missing local import: {relative}: {name}')
                    elif top and top not in sys.stdlib_module_names | external:
                        errors.append(f'Undeclared import: {relative}: {name}')
    model_tree = trees.get('resmamba/model.py')
    fields = set()
    for node in ast.walk(model_tree):
        if isinstance(node, ast.ClassDef) and node.name == 'ModelConfig':
            fields = {n.target.id for n in node.body if isinstance(n, ast.AnnAssign)}
    configs = list((root/'configs').glob('*.json')) + [root/'gpu_config.json']
    for path in configs:
        cfg = json.loads(path.read_text(encoding='utf-8'))
        if cfg['model']['num_classes'] != cfg['data']['num_classes']:
            errors.append(f'Class count mismatch: {path.name}')
        if set(cfg['model']) - fields:
            errors.append(f'Unknown ModelConfig fields: {path.name}')
        if len(cfg['data']['class_names']) != cfg['data']['num_classes'] or len(cfg['data']['palette']) != cfg['data']['num_classes']:
            errors.append(f'Class metadata length: {path.name}')
        if len(cfg['model']['widths']) != 4 or len(cfg['model']['depths']) != 4:
            errors.append(f'Encoder stages: {path.name}')
        if cfg['training']['precision'] not in ('fp32', 'fp16', 'bf16'):
            errors.append(f'Precision: {path.name}')
        if cfg['validation']['overlap'] >= cfg['validation']['size']:
            errors.append(f'Invalid tile overlap: {path.name}')
    profile = json.loads((root/'gpu_profile.json').read_text(encoding='utf-8'))
    options = set()
    for node in ast.walk(trees['run.py']):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
            options.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
    for name, args in profile['commands'].items():
        if not (root/args[0]).is_file():
            errors.append(f'Missing GPU target: {name}')
        for arg in args:
            if arg.startswith('--') and arg not in options:
                errors.append(f'Unknown GPU argument: {name}: {arg}')
            if '{root}/' in arg and not (root/arg.split('{root}/', 1)[1]).is_file():
                errors.append(f'Missing GPU config: {arg}')
    for path in root.rglob('*'):
        if path.is_file() and path.suffix in ('.py', '.md', '.json', '.html', '.txt'):
            text = path.read_text(encoding='utf-8-sig')
            # English-only release text; Unicode scientific symbols are allowed.
            if any('\u4e00' <= c <= '\u9fff' for c in text):
                errors.append(f'Non-English release text: {path.relative_to(root)}')
            if path.suffix == '.md':
                for target in re.findall(r'\]\(([^)]+)\)', text):
                    if target.startswith(('https://', 'http://', '#', 'mailto:')):
                        continue
                    location = unquote(target.split('#', 1)[0].strip('<>'))
                    if location and not (path.parent/location).is_file():
                        errors.append(f'Missing documentation link: {path.name}: {location}')
    html = (root/'demo.html').read_text(encoding='utf-8')
    if '<script id="demo-payload" type="application/json">null</script>' not in html:
        errors.append('Missing demo payload marker')
    if 'No model prediction or benchmark score is included' not in html:
        errors.append('Missing initial-demo status')
    return {'python_files_parsed': len(trees), 'configs_checked': len(configs),
            'gpu_commands_checked': len(profile['commands']), 'errors': errors,
            'model_execution': False, 'gpu_execution': False, 'passed': not errors}


if __name__ == '__main__':
    result = check(Path(__file__).resolve().parents[1])
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
