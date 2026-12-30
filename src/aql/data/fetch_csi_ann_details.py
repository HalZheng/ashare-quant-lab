"""Polite single-thread fetcher for csindex announcement detail JSON with circuit breaker.

Why so conservative: earlier 6-thread bursts hit ~55 req/s and triggered the csindex WAF block page.
Here: strictly sequential, >=0.70s between request starts (<=1.43 req/s), on non-JSON/WAF block sleeps 90s
then retries same id; on a second consecutive block sleeps 180s and switches to slow interval 1.6s for rest.
Already-cached ids are skipped.

Run: .venv/Scripts/python.exe -u -m aql.data.fetch_csi_ann_details
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "em_ref_v1" / "csi_ann"
DETAILS_DIR = OUT / "details"


def main() -> None:
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(OUT / "announcement_list_all.parquet")
    # Formal announcements plus non-announcement items whose title mentions 沪深300 or 中证500 (safety margin)
    sub = df[
        (df["theme"] == "指数调样")
        & (df["publishDate"] >= "2009-11-01")
        & ((df["noticeType"] == "announcement") | (df["title"].str.contains("沪深300|中证500", na=False)))
    ].sort_values(["publishDate", "id"])
    ids = sorted(set(int(x) for x in sub["id"].tolist()))

    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
            "Referer": "https://www.csindex.com.cn/",
            "Accept": "application/json, text/plain, */*",
        }
    )

    def cached_ok(iid: int) -> bool:
        fp = DETAILS_DIR / f"{iid}.json"
        if not fp.exists():
            return False
        try:
            j = json.loads(fp.read_text(encoding="utf-8"))
            return j.get("code") == "200" and isinstance(j.get("data"), dict)
        except Exception:
            return False

    todo = [i for i in ids if not cached_ok(i)]
    print(f"total target ids={len(ids)}, cached ok={len(ids) - len(todo)}, todo={len(todo)}", flush=True)

    interval = 0.70
    last_start = 0.0
    block_count_consec = 0
    t0 = time.time()
    done = 0
    hard_fail: list[int] = []

    for iid in todo:
        ok = False
        for attempt in range(6):
            wait = interval - (time.time() - last_start)
            if wait > 0:
                time.sleep(wait)
            last_start = time.time()
            try:
                r = s.get(
                    "https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById",
                    params={"id": iid},
                    timeout=15,
                )
                if r.status_code != 200:
                    raise ValueError(f"http status {r.status_code} body[:60]={r.text[:60]!r}")
                j = r.json()
                if j.get("code") == "200" and isinstance(j.get("data"), dict):
                    tmp = DETAILS_DIR / f"{iid}.json.tmp{os.getpid()}"
                    tmp.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp, DETAILS_DIR / f"{iid}.json")
                    ok = True
                    block_count_consec = 0
                    break
                raise ValueError(f"api code={j.get('code')} msg={j.get('msg')}")
            except Exception as exc:  # noqa: BLE001
                block_count_consec += 1
                print(
                    f"[csindex-fetch] id={iid} attempt {attempt + 1} blocked/err: {str(exc)[:100]}; "
                    f"sleeping ({90 if block_count_consec <= 1 else 180}s)",
                    flush=True,
                )
                time.sleep(90 if block_count_consec <= 1 else 180)
                if block_count_consec >= 2:
                    interval = max(interval, 1.6)
                last_start = time.time()
                # fresh session to drop poisoned keep-alive connection
                try:
                    s.close()
                except Exception:
                    pass
                s = requests.Session()
                s.headers.update(
                    {
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
                        "Referer": "https://www.csindex.com.cn/",
                        "Accept": "application/json, text/plain, */*",
                    }
                )
        if not ok:
            hard_fail.append(iid)
            print(f"[csindex-fetch] HARD FAIL id={iid}", flush=True)
        done += 1
        if done % 25 == 0 or done == len(todo) or not ok:
            print(
                f"[csindex-fetch] processed {done}/{len(todo)} (elapsed={time.time() - t0:.0f}s, interval={interval:.2f}s, hard_fail={len(hard_fail)})",
                flush=True,
            )

    summary: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_target_ids": len(ids),
        "cached_verified_count": sum(1 for i in ids if cached_ok(i)),
        "hard_fail_ids": hard_fail,
        "final_interval_sec": interval,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "polite_fetch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
