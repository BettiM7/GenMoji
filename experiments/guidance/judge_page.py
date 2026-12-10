"""Write an HTML page that shows each image with the judge's answers next to a human's scores.

For inspecting the judge. The page shows no condition, so the package stays
blind. Open it after you finish the packages you are scoring, so that the
judge's answers cannot shift your own criteria.

  python experiments/guidance/judge_page.py REVIEW_JSON KEY_JSON IMAGES_DIR OUTPUT_HTML

IMAGES_DIR is the extracted package's images/ folder; the page links to the
images there, so keep both where they are.
"""

import argparse
import html
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import judge  # noqa: E402
from genmoji.review_stats import element_group  # noqa: E402

GROUP_NAMES = {"object": "oggetto", "emotion": "emozione", "attribute": "attributo", "action": "azione"}


def build(review, key, images, output):
    spec, answers = judge.questions(), judge.load_cache()
    human = {Path(row["image"]).stem: row for row in review["images"]}
    cards, pairs = [], {}
    for identifier in sorted(key):
        entry = key[identifier]
        row = human[identifier]
        elements = []
        for element, question in zip(row["expected_elements"], spec["questions"][entry["prompt_id"]]):
            answer = answers.get((entry["source_image_sha256"], question["question"] + spec["answer_suffix"]))
            if answer is None:
                raise SystemExit(f"No judge answer for {identifier}: run the judge first")
            judged = int(answer["p_yes"] > judge.THRESHOLD)
            score = element["score"]
            group = element_group(element["type"])
            elements.append({"group": GROUP_NAMES.get(group, group), "question": question["question"],
                             "p": round(answer["p_yes"], 3), "judge": judged,
                             "human": score if score in (0, 1, "NA") else None})
            if score in (0, 1):
                for name in ("tutti", GROUP_NAMES.get(group, group)):
                    pairs.setdefault(name, []).append((score, judged))
        src = os.path.relpath(Path(images) / f"{identifier}.png", Path(output).parent)
        cards.append({"id": identifier, "src": src, "prompt": row["prompt"].split(",")[0],
                      "elements": elements})
    summary = []
    for name, values in pairs.items():
        k = judge.kappa(values)
        summary.append({"name": name, "pairs": len(values),
                        "agree": sum(a == b for a, b in values) / len(values), "kappa": k,
                        "judge_yes_you_no": sum(a == 0 and b == 1 for a, b in values),
                        "judge_no_you_yes": sum(a == 1 and b == 0 for a, b in values)})
    return cards, summary


PAGE = """<!doctype html>
<html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Giudice vs i tuoi voti · __TITLE__</title>
<style>
:root{font-family:system-ui,sans-serif;color:#192330;background:#f5f6f8}
main{max-width:1200px;margin:20px auto;padding:0 16px}
h1{font-size:1.4em;margin:0 0 4px}
.note{color:#56606d;margin:4px 0 12px;max-width:900px}
table.summary{border-collapse:collapse;margin:8px 0 14px;background:white}
table.summary th,table.summary td{border:1px solid #dbe0e8;padding:4px 10px;text-align:right}
table.summary th:first-child,table.summary td:first-child{text-align:left}
.controls{display:flex;gap:16px;flex-wrap:wrap;align-items:center;background:white;border:1px solid #dbe0e8;
  border-radius:10px;padding:10px 14px;position:sticky;top:0;z-index:1}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px;margin-top:14px}
.card{background:white;border:1px solid #dbe0e8;border-radius:12px;padding:10px}
.card img{width:100%;max-width:310px;display:block;margin:0 auto 6px;border-radius:6px;background:#eee}
.card h2{font-size:.95em;margin:2px 0 6px}
.card .id{color:#56606d;font-weight:normal}
.el{border-top:1px solid #eef0f4;padding:5px 0;font-size:.88em}
.el .q{color:#2a3440}
.el .ans{display:flex;gap:10px;margin-top:3px;flex-wrap:wrap}
.tag{border-radius:6px;padding:1px 7px;border:1px solid #c9cfd8;background:#f7f8fa}
.yes{border-color:#2f7d4f;color:#1f5a37;background:#eaf6ee}
.no{border-color:#a33b3b;color:#7a2424;background:#fbecec}
.mismatch{background:#fff7e0;border-radius:6px;padding-left:4px;padding-right:4px}
.flag{font-weight:600}
</style>
<main>
<h1>Giudice vs i tuoi voti · __TITLE__</h1>
<p class="note">Per ogni immagine: la domanda che il giudice ha ricevuto, la sua risposta (con la probabilità del «sì»)
e il tuo voto. Il giudice dice «sì» quando la probabilità supera 50%. La pagina non mostra modello né scala.
I tuoi voti restano quelli che hai consegnato: questa pagina serve solo a capire se il giudice è affidabile.</p>
<table class="summary"><thead><tr><th>Dettagli</th><th>Coppie</th><th>Stessa risposta</th><th>κ</th>
<th>Giudice sì, tu no</th><th>Giudice no, tu sì</th></tr></thead><tbody id="summary"></tbody></table>
<div class="controls">
<label><input type="checkbox" id="only" checked> Solo immagini con disaccordi</label>
<label>Tipo <select id="group"><option value="">tutti</option></select></label>
<label>Disaccordo <select id="direction"><option value="">qualsiasi</option>
<option value="judge-yes">giudice sì, tu no</option><option value="judge-no">giudice no, tu sì</option></select></label>
<span id="count"></span>
</div>
<div class="grid" id="grid"></div>
</main>
<script>
const cards = __CARDS__, summary = __SUMMARY__;
const get = id => document.getElementById(id);
const pct = v => `${Math.round(100 * v)}%`;
get('summary').innerHTML = summary.map(s => `<tr><td>${s.name}</td><td>${s.pairs}</td><td>${pct(s.agree)}</td>
<td>${s.kappa === null ? '–' : s.kappa.toFixed(2)}</td><td>${s.judge_yes_you_no}</td><td>${s.judge_no_you_yes}</td></tr>`).join('');
const groups = [...new Set(cards.flatMap(c => c.elements.map(e => e.group)))];
groups.forEach(g => get('group').add(new Option(g, g)));
const humanText = h => h === 1 ? 'presente' : h === 0 ? 'assente' : h === 'NA' ? 'non chiaro' : '–';
const mismatch = e => (e.human === 0 || e.human === 1) && e.human !== e.judge;
function matches(e){
  const group = get('group').value, direction = get('direction').value;
  if (group && e.group !== group) return false;
  if (direction === 'judge-yes' && !(e.judge === 1 && e.human === 0)) return false;
  if (direction === 'judge-no' && !(e.judge === 0 && e.human === 1)) return false;
  return !get('only').checked && !direction ? true : mismatch(e);
}
function render(){
  const shown = cards.filter(c => c.elements.some(matches));
  get('count').textContent = `${shown.length} immagini su ${cards.length}`;
  get('grid').replaceChildren(...shown.map(c => {
    const card = document.createElement('article'); card.className = 'card';
    const img = document.createElement('img'); img.src = c.src; img.alt = c.prompt; img.loading = 'lazy';
    const title = document.createElement('h2'); title.textContent = c.prompt + ' ';
    const id = document.createElement('span'); id.className = 'id'; id.textContent = c.id; title.append(id);
    card.append(img, title);
    c.elements.forEach(e => {
      const row = document.createElement('div'); row.className = 'el' + (mismatch(e) ? ' mismatch' : '');
      const q = document.createElement('div'); q.className = 'q'; q.textContent = `${e.group}: ${e.question}`;
      const ans = document.createElement('div'); ans.className = 'ans';
      const j = document.createElement('span'); j.className = 'tag ' + (e.judge ? 'yes' : 'no');
      j.textContent = `Giudice: ${e.judge ? 'sì' : 'no'} (${pct(e.p)} sì)`;
      const h = document.createElement('span');
      h.className = 'tag ' + (e.human === 1 ? 'yes' : e.human === 0 ? 'no' : '');
      h.textContent = `Tu: ${humanText(e.human)}`;
      ans.append(j, h);
      if (mismatch(e)) { const f = document.createElement('span'); f.className = 'flag'; f.textContent = '✗ disaccordo'; ans.append(f); }
      row.append(q, ans); card.append(row);
    });
    return card;
  }));
}
['only', 'group', 'direction'].forEach(id => get(id).addEventListener('change', render));
render();
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("review")
    parser.add_argument("key")
    parser.add_argument("images")
    parser.add_argument("output")
    args = parser.parse_args()
    review = json.loads(Path(args.review).read_text())
    cards, summary = build(review, json.loads(Path(args.key).read_text()), args.images, args.output)
    data = lambda value: json.dumps(value, ensure_ascii=True).replace("<", "\\u003c")
    page = (PAGE.replace("__TITLE__", html.escape(review.get("package", "")))
            .replace("__CARDS__", data(cards)).replace("__SUMMARY__", data(summary)))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(page)
    disagreements = sum(any((e["human"] in (0, 1)) and e["human"] != e["judge"] for e in c["elements"]) for c in cards)
    print(f"Wrote {args.output}: {len(cards)} images, {disagreements} with at least one disagreement")


if __name__ == "__main__":
    main()
