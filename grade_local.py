"""Grade the anonymised answer images with a locally served model (vLLM, OpenAI-
compatible API), replicating Step 2 of the llm_assisted_grading pipeline.

Kept identical to the GPT-5.1 run: the prompt text (utils.build_grading_prompt with
the repo's config), the Question-1 version rule (config.QUESTION1_VERSION), the image
encoding, text-then-image order, and the score parser (utils.extract_score_flag).
Changed: the API (chat completions on a local vLLM server instead of the OpenAI Batch
API) and the logging (one row per request with timing and token counts).

Output: JSONL, one line per (identifier, iteration). Re-running resumes: finished
pairs are skipped.

Model-level settings (recorded in every row, reported in the Methodology):
  --thinking on|off|default  passes chat_template_kwargs={"enable_thinking": ...} to the
                             model's chat template (Qwen/Gemma style); "default" sends nothing.
  --system-prompt-file F     a model's own recommended system prompt (needed by Magistral to
                             switch on reasoning). The grading prompt itself is never changed.
Score: 'score'/'flag' come from the repository parser, unchanged (same as GPT-5.1).
'score_decimal' is a diagnostic re-parse that keeps half points; it is only used to
quantify the parser's truncation as a limitation.

Example:
  python grade_local.py --test FIRST_BONUS_TEST --lang ENG --model qwen3.5-27b \
      --images ../data/FIRST_BONUS_TEST_ENG_processed --questions questions/FIRST_BONUS_TEST_ENG_QUESTIONS.xlsx \
      --out results/qwen3.5-27b/FIRST_BONUS_TEST_ENG.jsonl --iterations 5 --concurrency 32
"""
import argparse, json, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent / "llm_assisted_grading"
sys.path.insert(0, str(REPO))
from src import config, utils  # noqa: E402  (unchanged repo code)
from openai import OpenAI  # noqa: E402

THINK_RE = re.compile(r"^.*?(</think>|\[/THINK\])", re.S)
DEC_RE = re.compile(r"Total[^0-9]*([0-9]+(?:[.,][0-9]+)?)\s*/\s*10", re.I)


def decimal_score(text: str):
    """Diagnostic only: last 'Total: X/10' with decimals kept."""
    hits = DEC_RE.findall(text or "")
    return float(hits[-1].replace(",", ".")) if hits else None


def jobs_for(images: Path, questions: Path, limit: int | None):
    table = utils.build_bonus_test_dictionary(utils.load_questions_table(questions))
    items, skipped = [], []
    for img in sorted(images.glob("*.jpg")):
        parsed = utils.parse_processed_filename(img.stem)
        if parsed is None:
            skipped.append(img.name); continue
        _, version, group, q_label = parsed
        vkey = config.QUESTION1_VERSION if q_label == "QUESTION1" else version
        try:
            entry = table[group][vkey]
        except KeyError:
            skipped.append(img.name); continue
        prompt = utils.build_grading_prompt(entry["Question"], entry["Solution"], entry["Grading Key"])
        items.append((img, prompt))
    if limit:
        items = items[:limit]
    return items, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--questions", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (pilot)")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    ap.add_argument("--system-prompt-file", type=Path, default=None)
    ap.add_argument("--max-error-share", type=float, default=0.2,
                    help="exit with code 3 if more than this share of requests fail (added 13 Nov 2026)")
    a = ap.parse_args()

    items, skipped = jobs_for(a.images, a.questions, a.limit)
    print(f"{len(items)} images, {len(skipped)} skipped: {skipped[:5]}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            r = json.loads(line)
            if r.get("error") is None:
                done.add((r["identifier"], r["iteration"]))
    todo = [(it, img, p) for it in range(1, a.iterations + 1) for img, p in items if (img.stem, it) not in done]
    print(f"{len(done)} already done, {len(todo)} requests to run", flush=True)

    sys_prompt = a.system_prompt_file.read_text(encoding="utf-8") if a.system_prompt_file else None
    extra = {} if a.thinking == "default" else {"chat_template_kwargs": {"enable_thinking": a.thinking == "on"}}
    client = OpenAI(base_url=a.base_url, api_key="local", timeout=a.timeout, max_retries=2)
    lock = threading.Lock()
    fh = open(a.out, "a", encoding="utf-8")

    def one(it, img, prompt):
        t0 = time.time(); start = datetime.now(timezone.utc).isoformat()
        rec = {"model": a.model, "test": a.test, "lang": a.lang, "identifier": img.stem,
               "iteration": it, "start_utc": start, "error": None, "thinking": a.thinking,
               "system_prompt": a.system_prompt_file.name if a.system_prompt_file else None}
        try:
            messages = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": utils.encode_image_to_data_url(img)}}]}]
            resp = client.chat.completions.create(model=a.model, max_tokens=a.max_tokens,
                                                  messages=messages, extra_body=extra or None)
            msg = resp.choices[0].message
            raw = msg.content or ""
            answer = THINK_RE.sub("", raw).strip()  # drop thinking if the server did not split it off
            score, flag = utils.extract_score_flag(answer)
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            if not reasoning:  # server did not split the reasoning off: keep the think block we removed
                m = THINK_RE.match(raw)
                reasoning = re.sub(r"^\s*(<think>|\[THINK\])|(</think>|\[/THINK\])\s*$", "", m.group(0)).strip() if m else None
            rec.update(output=answer, reasoning=reasoning,
                       score=score, flag=flag, parse_ok=score is not None,
                       score_decimal=decimal_score(answer),
                       finish_reason=resp.choices[0].finish_reason,
                       prompt_tokens=resp.usage.prompt_tokens, completion_tokens=resp.usage.completion_tokens)
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)
        rec["latency_s"] = round(time.time() - t0, 3)
        rec["end_utc"] = datetime.now(timezone.utc).isoformat()
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
        return rec

    t_start = time.time(); n = errs = 0
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        futs = [pool.submit(one, *job) for job in todo]
        for f in as_completed(futs):
            r = f.result(); n += 1; errs += r["error"] is not None
            if n % 50 == 0 or n == len(todo):
                el = time.time() - t_start
                print(f"{n}/{len(todo)} done, {errs} errors, {el/60:.1f} min, {n/el*3600:.0f} req/h", flush=True)
    fh.close()
    print(json.dumps({"requests": n, "errors": errs, "wall_s": round(time.time() - t_start, 1),
                      "concurrency": a.concurrency}), flush=True)
    if n and errs / n > a.max_error_share:  # fail the job, so that dependent jobs (afterok) do not start
        print(f"ERROR: {errs}/{n} requests failed (> {a.max_error_share:.0%}); exiting with code 3", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
