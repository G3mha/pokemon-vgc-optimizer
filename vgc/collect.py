"""One-time download of public Regulation E replays from Pokémon Showdown.

The repo ships the result (data/raw/regE_replays.jsonl.gz), so reproducing the
experiment never needs this. Each record keeps only what parsing needs: replay id,
timestamps, ladder ratings, the team-preview lines, the result, a hash of each
player's Showdown id so matches can be grouped by player, and the battle lines that
reveal what each side brought, used and held. Usernames, chat and nicknames are
dropped; the rest of the turn-by-turn log isn't kept. The hash is for grouping, not anonymity: the replay id
opens the public replay, usernames included.
"""
import gzip
import hashlib
import http.client
import io
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FORMAT = "gen9vgc2023regulatione"
BASE = "https://replay.pokemonshowdown.com"
HEADERS = {"User-Agent": "vgc-team-recommender research script"}
SNAPSHOT = Path("data/raw/regE_replays.jsonl.gz")
PARTIAL = Path("data/tmp/replays.partial.jsonl")


def _get(url, tries=5):
    err = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except (OSError, http.client.HTTPException, ValueError) as e:  # dropped connections, timeouts, bad JSON
            err = e
        time.sleep(2**attempt)
    raise RuntimeError(f"giving up on {url}: {err}")


def list_replays():
    """Every public replay of the format, newest first (search pages hold 50; a 51st means more)."""
    out, before = [], None
    while True:
        page = _get(f"{BASE}/search.json?format={FORMAT}" + (f"&before={before}" if before else ""))
        out += page[:50]
        if len(page) <= 50:
            return out
        before = page[49]["uploadtime"]
        time.sleep(0.3)


def _toid(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def player_hash(name):
    return hashlib.sha256(_toid(name).encode()).hexdigest()[:12]


IDENT = re.compile(r"p([12])([a-d]?): ([^|]*)")
SWITCHES = {"switch", "drag", "replace"}
# -activate carries Skill Swap and other ability transfers; -transform marks a Ditto copying moves
REVEALS = {"move", "-item", "-enditem", "-ability", "-terastallize", "-activate", "-transform"}


def battle_lines(log):
    """Switch-ins, moves, and item, ability and Tera reveals, with each nickname replaced by its species.

    Only battle-protocol lines are kept ('-' tags and the named ones), never chat, so no player-written
    text is stored. Lines keep their [from]/[of] tags and field slots (p1a, p1b), so who owns a revealed
    item, and which slot Zoroark's Illusion was hiding in, can be decided later.
    """
    species, out = {}, []
    for line in log.split("\n"):
        parts = line.split("|")
        tag = parts[1] if len(parts) > 2 else ""
        if tag in SWITCHES:
            m = IDENT.match(parts[2])
            species[(m[1], m[3])] = parts[3].split(", ")[0]
            out.append(f"{tag}|p{m[1]}{m[2]}: {species[(m[1], m[3])]}")
        elif tag in REVEALS or (tag.startswith("-") and ("item: " in line or "ability: " in line)):
            out.append(IDENT.sub(lambda m: f"p{m[1]}{m[2]}: {species.get((m[1], m[3]), '?')}", "|".join(parts[1:])))
    return out


def compact(replay):
    names, elo, poke, win, tie, played_at = {}, {}, [], None, False, None
    rules, rated, turns, lost = [], None, 0, {}
    for line in replay["log"].split("\n"):
        parts = line.split("|")
        tag = parts[1] if len(parts) > 1 else ""
        if tag == "rule":
            rules.append(parts[2])
        elif tag == "rated":
            rated = parts[2] if len(parts) > 2 else ""
        elif tag == "turn":
            turns += 1
        elif tag == "-message":
            for ending, how in ((" forfeited.", "forfeit"), (" lost due to inactivity.", "timer")):
                if parts[2].endswith(ending):
                    lost[_toid(parts[2][: -len(ending)])] = how
        elif tag == "t:" and played_at is None:
            played_at = int(parts[2])
        elif tag == "player" and len(parts) > 3 and parts[3]:
            names.setdefault(parts[2], _toid(parts[3]))
            if len(parts) > 5 and parts[5].isdigit():
                elo.setdefault(parts[2], int(parts[5]))
        elif tag == "poke":
            poke.append(f"{parts[2]}|{parts[3]}")
        elif tag == "win":
            win = _toid(parts[2])
        elif tag == "tie":
            tie = True
    winner = 0 if tie else next((int(side[1]) for side, n in names.items() if n == win), None)
    return {
        "id": replay["id"],
        "uploadtime": replay["uploadtime"],
        "played_at": played_at,
        "rating": replay.get("rating"),
        "elo": [elo.get("p1"), elo.get("p2")],
        "winner": winner,
        "players": [player_hash(names[s]) if s in names else None for s in ("p1", "p2")],
        "rules": rules,
        "rated": rated,  # None unrated, "" ladder, or a label such as "Tournament battle"
        "turns": turns,
        "lost_by": [lost.get(names.get(s)) for s in ("p1", "p2")],  # "forfeit" or "timer" for the side that ended it
        "poke": poke,
        "battle": battle_lines(replay["log"]),
    }


def _fetch(replay_id):
    time.sleep(0.2)
    rep = _get(f"{BASE}/{replay_id}.json")
    return compact(rep) if rep else None


def _read_partial():
    records = {}
    if PARTIAL.exists():
        for line in PARTIAL.open():
            try:
                r = json.loads(line)
            except ValueError:  # a line cut short by an interrupted run
                continue
            records[r["id"]] = r
    return records


def collect(workers=3, ids=None):
    """Fetch every listed replay, or exactly `ids` (to refresh a snapshot without changing its set)."""
    PARTIAL.parent.mkdir(parents=True, exist_ok=True)
    done = _read_partial()
    listing = ids if ids is not None else [r["id"] for r in list_replays()]
    todo = [i for i in listing if i not in done]
    print(f"{len(listing)} replays listed, {len(done)} already fetched, {len(todo)} to go")
    with PARTIAL.open("a") as f, ThreadPoolExecutor(workers) as pool:
        for i, rec in enumerate(pool.map(_fetch, todo), 1):
            if rec:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            if i % 500 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    records = sorted(_read_partial().values(), key=lambda r: r["id"])
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(SNAPSHOT, "wb", mtime=0) as gz, io.TextIOWrapper(gz, "utf-8") as out:
        for r in records:
            out.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    PARTIAL.unlink()  # the snapshot holds it all now; a stale copy would make the next download reuse old records
    print(f"wrote {len(records)} replays to {SNAPSHOT}")
