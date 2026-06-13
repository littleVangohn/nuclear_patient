# Vision Safeguards

This document summarizes the camera-side safeguards used in the current
competition build. LiDAR fusion is intentionally left as an integration
interface; the controls below are implemented in the vision module.

## Person Detection

- YOLO is restricted to the `person` class.
- Low-confidence detections are filtered before tracking.
- Boxes must satisfy minimum height, area, and aspect-ratio checks.
- Chair-like bottom-heavy boxes are rejected unless they are extremely
  confident and geometrically plausible.
- Duplicate boxes are removed and the number of displayed detections is capped.

## Stale Box Control

- Internal tracking memory is separated from display memory.
- A track must be stable across multiple frames, or have very high confidence,
  before it is displayed.
- When a person leaves the frame, the visible box disappears quickly instead of
  staying at the previous position.
- The display layer hides old AI results if the inference thread is delayed.

## Identity Confirmation

- Identity is confirmed only after multi-frame voting.
- Candidate identities are not written into long-term ReID memory.
- The same confirmed person cannot be assigned to two active tracks at the same
  time.
- If a person is deleted or updated, identity caches are invalidated.

## Photo And Screen Spoof Resistance

- Face-only detection is disabled by default. A face cannot create a person
  target by itself.
- Recognition is body-first: the system must first detect and track a person.
- A face must be geometrically plausible inside the person box:
  - located in the upper body/head region,
  - proportional to the body box,
  - horizontally close to the body center.
- This reduces the risk that a printed photo, phone screen, or face image held
  in the hand is used as the identity of the tracked body.

## Camera Reliability

- The C922 stream is opened through the backend camera service instead of
  competing with the browser for the camera.
- The camera opener verifies that a real frame can be read before accepting a
  device index.
- Threaded capture is used so web streaming and AI inference do not block each
  other.
- If the capture thread stops producing fresh frames, stale frames are rejected
  and the camera is reopened.

## Demo Interpretation

The system is designed as a safety-monitoring prototype, not a clinical release
instrument. It can demonstrate identity tracking, contact history, radiation
profile association, and safety alerts. Clinical radiation release decisions
still require hospital procedures and calibrated radiation survey meters.
