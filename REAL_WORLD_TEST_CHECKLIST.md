# HelmetCheck — Real-world demo test checklist

Run before the hackathon demo/submission. Record device, browser,
network, date/time and result for each row. A row passes only if
ALL its pass criteria hold; note any failure honestly, do not hide it.

## A. Android phone (primary demo device)
- [ ] Open https://helmet-check.streamlit.app/ on Chrome Android.
      Pass: app loads, no error banner, tabs visible, text readable.
- [ ] Photo check: Sample 3 and Sample 4.
      Pass: Sample 3 = riders boxed green/yellow with counts;
      Sample 4 = 1 helmet + 1 no-helmet, red box on no-helmet rider.
- [ ] Live camera: tap START, allow permission.
      Pass: BACK camera opens by default (not front), Stable HD
      selected, video clear (no grey pixel blocks) within ~10 s.
- [ ] Point back camera at a person with helmet, then without.
      Pass: green Helmet box / red No Helmet box appears live within
      ~3 s each, confidence shown, count banner updates.
- [ ] Point camera at objects only (chair, door, poster, wall) 30 s.
      Pass: NO rider verdict shown for objects.
- [ ] Move camera slowly / rider walks through frame.
      Pass: box follows rider, no crash, video stays watchable.
- [ ] Tap STOP, restart live once.
      Pass: stream stops and restarts cleanly, no frozen frame.

## B. Laptop (Chrome/Edge, webcam)
- [ ] Open live app, Photo samples 1-4.
      Pass: correct verdicts as in A, dashboard counts update.
- [ ] Live camera START (front webcam fallback expected).
      Pass: stream starts, face/person boxed, verdict after ~1-3 s,
      no objects misread as riders in 30 s.
- [ ] Video check: upload a short rider clip.
      Pass: per-rider events with IDs/timestamps, annotated MP4 plays,
      one deduped event per violating rider (not per frame).
- [ ] Dashboard: filters, safety score, download Evidence PDF/CSV/JSON.
      Pass: files download and open; uncertain = Needs Review, not
      counted as violation.

## C. Weaker mobile network (4G throttled / weak signal / hotspot)
- [ ] Load app on mobile data (Wi-Fi off).
      Pass: loads without error; note load time.
- [ ] Live camera on Stable HD for 60 s.
      Pass: video usable; if pixel blocks/freezing occur, switch to
      Smooth (960x540) — pass if Smooth becomes clear/stable.
- [ ] Photo upload (one real phone photo, helmet and no-helmet).
      Pass: verdict returns, no timeout; note response time.
- [ ] If WebRTC cannot connect on this network:
      Pass: snapshot backup check in Live tab still gives a verdict;
      record network type (TURN relay is the known fix).

## D. Safety / honesty checks
- [ ] Blurry/tiny head photo. Pass: Needs Review, not a forced verdict.
- [ ] Group photo with no detectable rider. Pass: Needs Review,
      never a whole-photo guess.
- [ ] Evidence PDF. Pass: event ID, timestamp+timezone, checkpoint,
      confidence, human-verification disclaimer present.
- [ ] FastAPI (only if demoing it): run on 127.0.0.1 only.
      Pass: /health ok, /predict works locally. It has NO AUTH —
      never expose it on a public host/network.

## Record
| Date/time | Device | Browser | Network | Sections passed | Failures / notes |
|---|---|---|---|---|---|
|  |  |  |  | A / B / C / D |  |
