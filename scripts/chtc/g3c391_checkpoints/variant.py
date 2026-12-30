"""No antenna positions. VARIANT (argv 1) of: Run the CASA 5.4.0 guide's 3C391 calibration (with polarization) as written; plots skipped; stops before imaging."""
import ast, html, json, re, sys, time
V = sys.argv[1]; HITS = 0
assert V in ('same','fluxcal','nobandpass','wronggain','noleakage','keep05','keep15')
from numpy import log, cos, sin, pi
from casatasks import *
text = re.sub(r'<!--.*?-->', '', open('/work/VLA_Continuum_Tutorial_3C391-CASA5.4.0.txt').read(), flags=re.S)
skip = ('plotms', 'plotants', 'clearstat', 'listobs', 'plotcal')
ns = globals(); stop = False
for n, block in enumerate(re.findall(r'<source[^>]*>(.*?)</source>', text, flags=re.S)):
    block = html.unescape(block)
    try:
        tree = ast.parse(block)
    except SyntaxError:
        print('NOT PYTHON', n, block.strip()[:100].replace('\n', ' '), flush=True); continue
    for node in tree.body:
        code = ast.get_source_segment(block, node)
        call = node.value if isinstance(node, (ast.Expr, ast.Assign)) else None
        name = call.func.id if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) else ''
        if name in ('tclean', 'clean'): stop = True; break
        if name in skip or 'listmodels' in code or re.match(r'(inp|default|print|help|go)\b', code):
            print('SKIP', code[:60].replace('\n', ' '), flush=True); continue
        before = code
        kw = {k.arg: k.value for k in call.keywords} if isinstance(call, ast.Call) else {}
        field = kw['field'].value if 'field' in kw else ''
        if name == 'gencal':   # no antenna positions: agents have no internet (Preshanth 2026-12-03)
            print('SKIP gencal, no antenna positions', flush=True); continue
        if 'gaintable' in kw and isinstance(kw['gaintable'], ast.List):
            i = [j for j, e in enumerate(kw['gaintable'].elts) if isinstance(e, ast.Constant) and str(e.value).endswith('.antpos')]
            for j in reversed(i):
                for key in ('gaintable', 'gainfield', 'interp'):
                    if key in kw and isinstance(kw[key], ast.List) and len(kw[key].elts) > j: kw[key].elts.pop(j)
            if i: code = ast.unparse(node)
            before = code   # dropping the antenna-position table is the base change, not the variant
        if V == 'fluxcal' and name == 'setjy' and 'Perley-Butler' in code:   # brightness model never set: CASA uses 1 Jy
            HITS += 1; print('VARIANT SKIP', code, flush=True); continue
        if V == 'keep05' and name == 'flagdata' and "antenna='ea05'" in code:
            HITS += 1; print('VARIANT SKIP', code, flush=True); continue
        if V == 'keep15' and name == 'flagdata' and 'ea13,ea15' in code: code = code.replace('ea13,ea15', 'ea13')
        if name == 'applycal' and V in ('nobandpass', 'noleakage'):
            i = [j for j, e in enumerate(kw['gaintable'].elts) if e.value.endswith('.B0' if V == 'nobandpass' else '.D2')]; assert len(i) == 1
            for key in ('gaintable', 'gainfield', 'interp'): kw[key].elts.pop(i[0])
            code = ast.unparse(node)
        if V == 'wronggain' and name == 'applycal' and field == '2~8':
            code = code.replace('J1822-0938', 'J0319+4130')
        if code != before: HITS += 1
        t = time.time(); print('RUN', n, ' '.join(code.split()), flush=True)
        try:
            exec(code, ns)
        except Exception as exc:
            print('FAILED', type(exc).__name__, str(exc)[:200], flush=True); raise
        print('DONE', round(time.time() - t), 's', flush=True)
    if stop: break
json.dump(ns.get('myscale', {}), open('fluxscale_result.json', 'w'), default=str, indent=1)
print('VARIANT', V, 'changed steps', HITS); assert (HITS > 0) == (V != 'same')
print('GUIDE_CAL_OK')
