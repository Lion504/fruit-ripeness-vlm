import sys, json, time, csv, os, httpx
out = sys.argv[1]; per = int(sys.argv[2])
os.makedirs(out, exist_ok=True)
H = {"User-Agent": "lookalike-dataset-research/0.1 (non-commercial university project)"}
c = httpx.Client(headers=H, timeout=60, follow_redirects=True)
last = [0.0]
def api(path, **p):
    dt = time.time() - last[0]
    if dt < 1.1: time.sleep(1.1 - dt)
    last[0] = time.time()
    for k in range(4):
        r = c.get("https://api.inaturalist.org/v1/" + path, params=p)
        if r.status_code == 200: return r.json()
        time.sleep(5 * (k + 1))
    r.raise_for_status()
TAX = [("persimmon", "Diospyros kaki"), ("cherry", "Prunus avium"), ("plantain", "Musa × paradisiaca"),
       ("quince", "Cydonia oblonga"), ("apricot", "Prunus armeniaca"), ("plum", "Prunus domestica")]
LIC = "cc0,cc-by,cc-by-sa,cc-by-nc"
ALLOWED = set(LIC.split(","))
rows = []
for cls, name in TAX:
    j = api("taxa", q=name, rank="species,hybrid,genus,species", per_page=5)
    cand = [t for t in j["results"] if t["name"].replace("×", "x").lower().replace(" x ", " ") == name.replace("×", "x").lower().replace(" x ", " ") or t["name"] == name]
    t = (cand or j["results"])[0]
    print(cls, "taxon", t["id"], t["name"], t.get("preferred_common_name"), file=sys.stderr, flush=True)
    seen_obs, peruser, got = set(), {}, []
    for tier in ("fruiting", "any"):
        for page in range(1, 6):
            if len(got) >= per: break
            q = dict(taxon_id=t["id"], quality_grade="research", photo_license=LIC, photos="true", per_page=200, page=page, order_by="votes")
            if tier == "fruiting": q.update(term_id=12, term_value_id=14)
            j = api("observations", **q)
            for o in j["results"]:
                if len(got) >= per: break
                if o["id"] in seen_obs: continue
                u = (o.get("user") or {}).get("login", "")
                if peruser.get(u, 0) >= 8: continue
                ph = [p for p in o.get("photos", []) if (p.get("license_code") or "").lower() in ALLOWED]
                if not ph: continue
                p = ph[0]
                seen_obs.add(o["id"]); peruser[u] = peruser.get(u, 0) + 1
                got.append(dict(cls=cls, taxon=t["name"], obs_id=o["id"], photo_id=p["id"], url=p["url"].replace("square", "large"),
                                licence=p["license_code"], attribution=p.get("attribution", ""), user=u, fruiting=int(tier == "fruiting"),
                                obs_url=o.get("uri", "")))
            if len(j["results"]) < 200: break
        print(cls, tier, len(got), file=sys.stderr, flush=True)
    d = os.path.join(out, cls); os.makedirs(d, exist_ok=True)
    for g in got:
        f = os.path.join(d, f"{g['photo_id']}.jpg")
        g["path"] = f
        if not os.path.exists(f):
            try:
                r = c.get(g["url"]); r.raise_for_status(); open(f, "wb").write(r.content)
            except Exception as e:
                print("fail", g["url"], e, file=sys.stderr); g["path"] = ""
            time.sleep(0.3)
    rows += [g for g in got if g["path"]]
with open(os.path.join(out, "..", "ATTRIBUTION_inaturalist.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["path", "cls", "taxon", "obs_id", "photo_id", "licence", "attribution", "user", "fruiting", "obs_url", "url"], extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
print("TOTAL", len(rows), file=sys.stderr)
