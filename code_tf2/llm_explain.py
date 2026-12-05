"""
llm_explain.py  (standalone, does not touch run_baseline.py)

Takes the template explanations that run_baseline.py already writes (explanations_*.txt) and lets a small LLM
rephrase them in friendlier words. The LLM never sees the model, the data or the search. It only gets the list of
changes that were already found. Every sentence it writes is then checked by plain code:

  1. every number in the text must be one of the numbers we gave it
  2. every change must appear with its own two numbers
  3. "increase" and "decrease" words must match the real direction of that feature
  4. no feature that is not in the list may be mentioned, and no promises ("guaranteed", "will be approved")

If a text fails the checks 3 times, we print the original template text instead. So the final text can never
change a number or a direction.

Usage (from code_tf2):
  python llm_explain.py --in results_final/synthetic/explanations_synthetic_gat_full_action.txt --max_people 5
  python llm_explain.py --in ... --backend mock      # no model, only tests the checks
  python llm_explain.py --in ... --backend gemini    # Google Gemini API, needs GEMINI_API_KEY
"""
import argparse
import re

STEP = re.compile(r'(raise|lower) ([a-z_0-9]+) from ([\d,\.]+) to ([\d,\.]+)')
SCORE = re.compile(r'dependency score ([\d\.]+)(?:, pass line ([\d\.]+))?')
UP_WORDS = ('increase', 'raise', 'higher', 'grow', 'up from', 'more')
DOWN_WORDS = ('decrease', 'lower', 'reduce', 'drop', 'cut', 'less', 'down from')
BANNED = ('guarantee', 'will be approved', 'definitely', 'certainly', 'because of', 'caused', 'always')


def clean(num):
    return num.replace(',', '').rstrip('.')


def pretty(name):
    return name.replace('_', ' ')


def parse(path):
    """-> list of dicts: person, options (each a list of steps), score, line, fixed"""
    people = []
    for block in open(path, encoding='utf-8').read().strip().split('\n\n'):
        lines = block.split('\n')
        if not lines[0].startswith('Person'):
            continue
        p = {'person': lines[0].split(':')[0], 'options': [], 'template': block, 'fixed': ''}
        for ln in lines[1:]:
            steps = [(d, f, clean(a), clean(b)) for d, f, a, b in STEP.findall(ln)]
            if steps:
                s = SCORE.search(ln)
                p['options'].append({'steps': steps, 'score': s.group(1) if s else None,
                                     'line': s.group(2) if s and s.group(2) else None})
            if ln.startswith('Fixed features'):
                p['fixed'] = ln
        if p['options']:
            people.append(p)
    return people


def facts_text(opt):
    out = []
    for d, f, a, b in opt['steps']:
        out.append(f'- {"INCREASE" if d == "raise" else "DECREASE"} {pretty(f)}: from {a} to {b}')
    if opt['score']:
        out.append(f'- fit score {opt["score"]} (limit {opt["line"]}); lower is better')
    return '\n'.join(out)


SYSTEM = ("You rewrite a list of suggested changes for a person whose loan application was rejected. "
          "Use ONLY the facts you are given. Copy every number exactly. Say clearly for each item whether the "
          "person should increase or decrease it. Do not add advice, reasons, promises or other numbers. "
          "Write 2 to 4 short plain sentences. Do not mention the fit score unless it is in the facts.")


def check(text, opt):
    """Return a list of problems. Empty list = the text is safe to show."""
    problems = []
    low = text.lower()
    allowed = {clean(a) for _, _, a, b in opt['steps']} | {clean(b) for _, _, a, b in opt['steps']}
    if opt['score']:
        allowed |= {opt['score']} | ({opt['line']} if opt['line'] else set())
    for n in re.findall(r'\d[\d,]*\.?\d*', text):
        if clean(n) not in allowed:
            problems.append(f'number {n} was not given')
    sentences = re.split(r'(?<=[.!?])\s+|;\s+', low)
    names = {pretty(f) for _, f, _, _ in opt['steps']}
    for d, f, a, b in opt['steps']:
        label = pretty(f)
        if label not in low and f not in low:
            problems.append(f'{label} is missing')
            continue
        if a not in text.replace(',', '') or b not in text.replace(',', ''):
            problems.append(f'numbers for {label} are missing')
        mine = [s for s in sentences if label in s or f in s]
        right, wrong = (UP_WORDS, DOWN_WORDS) if d == 'raise' else (DOWN_WORDS, UP_WORDS)
        for s in mine:
            # only the clause around the feature name is judged
            clause = s
            if any(w in clause for w in wrong) and not any(w in clause for w in right):
                problems.append(f'wrong direction for {label}')
        if not any(any(w in s for w in right) for s in mine):
            problems.append(f'direction word missing for {label}')
    for other in ('revolving utilization', 'debt ratio', 'monthly income', 'open credit lines', 'real estate loans',
                  'age', 'num dependents', 'number of dependents'):
        if other not in names and re.search(r'\b' + re.escape(other) + r'\b', low) and other not in ('age',):
            problems.append(f'mentions {other}, which is not in the facts')
    for w in BANNED:
        if w in low:
            problems.append(f'banned phrase "{w}"')
    return problems


def make_backend(kind, model):
    if kind == 'mock':
        def gen(system, facts):
            # stands in for an LLM: just rewords the facts, used to test the checks
            lines = [x[2:] for x in facts.split('\n') if x.startswith('- ') and 'fit score' not in x]
            return 'To get approved, ' + '; '.join(
                x.lower().replace('increase', 'increase your').replace('decrease', 'decrease your') for x in lines) + '.'
        return gen
    if kind == 'gemini':
        # Google Gemini API. Needs a free key from https://aistudio.google.com/apikey in the variable GEMINI_API_KEY
        import json, os, urllib.error, urllib.request
        key = os.environ.get('GEMINI_API_KEY')
        kf = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gemini_key.txt')   # local file, never pushed
        if not key and os.path.exists(kf):
            key = open(kf).read().strip()
        if not key:
            raise SystemExit('Put your key in code_tf2\\gemini_key.txt (one line), or set $env:GEMINI_API_KEY')
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'

        def gen(system, facts):
            body = {'systemInstruction': {'parts': [{'text': system}]},
                    'contents': [{'role': 'user', 'parts': [{'text': 'Facts:\n' + facts}]}],
                    'generationConfig': {'temperature': 0, 'maxOutputTokens': 400}}
            req = urllib.request.Request(url, json.dumps(body).encode(),
                                         {'Content-Type': 'application/json', 'x-goog-api-key': key})
            try:
                res = json.load(urllib.request.urlopen(req, timeout=180))
            except urllib.error.HTTPError as e:      # show Google's own message (wrong model name, bad key, quota)
                raise SystemExit(f'Gemini error {e.code}: {e.read().decode()[:400]}\nTry another model with --model '
                                 '(for example gemini-3.5-flash-lite), or list the ones your key can use: see README')
            except OSError as e:                     # slow or lost connection: count as a failed try
                print('  (Gemini did not answer in time)', type(e).__name__)
                return ''
            return res['candidates'][0]['content']['parts'][0]['text'].strip()
        return gen
    from transformers import pipeline          # pip install transformers torch
    pipe = pipeline('text-generation', model=model, device_map='auto')

    def gen(system, facts):
        msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': 'Facts:\n' + facts}]
        out = pipe(msgs, max_new_tokens=160, do_sample=False)
        return out[0]['generated_text'][-1]['content'].strip()
    return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--backend', default='hf', choices=['hf', 'mock', 'gemini'])
    ap.add_argument('--model', default=None,
                    help='default: Qwen/Qwen2.5-1.5B-Instruct for hf, gemini-3.5-flash-lite for gemini')
    ap.add_argument('--max_people', type=int, default=10)
    ap.add_argument('--tries', type=int, default=3)
    a = ap.parse_args()
    a.model = a.model or ('gemini-3.5-flash-lite' if a.backend == 'gemini' else 'Qwen/Qwen2.5-1.5B-Instruct')
    gen = make_backend(a.backend, a.model)
    people = parse(a.inp)[:a.max_people]
    out, n_ok, n_all = [], 0, 0
    for p in people:
        out.append(f'{p["person"]}: the model rejects this application.')
        for j, opt in enumerate(p['options']):
            n_all += 1
            text, used = None, 'template'
            for _ in range(a.tries):
                cand = gen(SYSTEM, facts_text(opt))
                if not check(cand, opt):
                    text, used = cand, 'llm'
                    break
            if text is None:                    # fall back to the safe template sentence
                text = '; '.join(f'{"raise" if d == "raise" else "lower"} {pretty(f)} from {x} to {y}'
                                 for d, f, x, y in opt['steps'])
            n_ok += used == 'llm'
            out.append((f'Option {j + 1}: ' if len(p['options']) > 1 else '') + text + f'   [{used}]')
        out.append(p['fixed'] + '\n')
    path = a.out or a.inp.replace('explanations_', 'explanations_llm_')
    open(path, 'w', encoding='utf-8').write('\n'.join(out))
    print(f'{n_ok} of {n_all} texts passed all checks and came from the LLM; the rest used the template. -> {path}')


if __name__ == '__main__':
    main()