# HelmetCheck — Submission Pack

Road Safety Hackathon 2027 · Theme: Protecting two-wheeler
riders and pedestrians · Monu Mishra

## What to submit (guidelines checklist)

| Item | File / link | Status |
|---|---|---|
| Idea document (8 points) | `IDEA_DOCUMENT.md` | Ready |
| Proof-of-concept repository (ZIP) | `HelmetCheck_PoC.zip` | Built from this repo; README has the 8 required sections |
| Live demo | https://helmet-check.streamlit.app/ | Live |
| Repository | https://github.com/alfrid420/helmet-check | Public |
| Demo video (≤ 2 min, Drive link) | `HelmetCheck_Demo_Video_Final.mp4` → upload to Drive, paste link in form + README | 20s problem / 70s solution working / 30s impact |
| Pitch deck (≤ 10 slides) | `HelmetCheck_Pitch_Deck.pdf` | 9 slides, 8 required topics |

## Marking scheme — where each mark is earned

| Criterion | Marks | Where it is shown |
|---|---:|---|
| Impact | 25 | Idea doc §2, §3, §6; deck problem + impact slides; WHO 42%/69% |
| Proof of concept | 20 | Live demo, repo ZIP, tests, simulated checkpoint feed |
| Novelty | 10 | Three states, motorcycle association, precision-first flag, evidence workflow |
| Technical approach | 10 | README §3–§5, `ARCHITECTURE.md`, `EVALUATION.md` |
| Problem definition | 10 | Idea doc §2–§3, deck problem slide |
| Feasibility | 10 | CPU-only, phone camera, human review, pilot protocol in `DEPLOYMENT_READINESS.md` |
| Demo video | 10 | 20/70/30 video: problem, product working, impact |
| Scalability | 5 | One gate → many checkpoints, same pipeline, per-checkpoint reports |

## Copy-paste fields

**Project title**
HelmetCheck — AI Helmet Detection for Every Rider

**One-line description**
HelmetCheck checks every rider live on camera, in photos and in
video — green for helmet, red for no helmet, yellow for needs
review — and turns flags into human-verified evidence reports.

**Live demo link**
https://helmet-check.streamlit.app/

**GitHub repo link**
https://github.com/alfrid420/helmet-check

**Demo video Drive link**
PASTE_DRIVE_LINK_HERE (upload `HelmetCheck_Demo_Video_Final.mp4`,
set sharing to "anyone with the link can view", then paste)

## Honest numbers (quote exactly)

- Single-rider: 95.4% accuracy, 583 held-out crops, 96.2%
  no-helmet recall.
- Multi-rider: recall 82.6% (257/311), precision proxy 69.1%,
  F1 proxy 0.753, extras 115, matched classification 91.4%,
  No-Helmet-state precision 80.0% (86 group photos, 311
  annotated heads; `EVALUATION.md`,
  `deployment_simulation/report.json`).
- No real roadside pilot has happened yet. Deployment evidence
  is a simulated checkpoint feed over held-out stills plus a
  written pilot protocol with acceptance gates.

## Submit order

1. Wake the live app and run the Demo tab once.
2. Upload demo video to Drive; paste the Drive link above and
   in the form.
3. Submit idea document, PoC ZIP, deck PDF, live link, repo
   link and video link.
4. Screenshot the submission confirmation.
