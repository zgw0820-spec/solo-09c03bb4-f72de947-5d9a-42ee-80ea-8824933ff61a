#!/usr/bin/env bash
# Streaming back-fill / seal walkthrough (pure curl).
# Requires: curl, python3 (only for pretty-printing JSON).
set -euo pipefail

API="${PUMP_API:-http://localhost:8000}"
pp() { python3 -m json.tool; }

json() { python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)))'; }

echo "# 0. Full reset for a reproducible run (drop_stream=true)"
# A plain /admin/reset keeps sealed readings and stream batches so they can
# be trained again; that would make this walkthrough non-repeatable.
curl -s -X POST "$API/admin/reset" -H 'content-type: application/json' \
  -d '{"drop_stream":true}' >/dev/null

echo "# 1. Segment 0..7 arrives out of order; sample 4 is late"
curl -s -X POST "$API/readings" -H 'content-type: application/json' \
  -d '{"worker_id":"rec","readings":[
        {"index":0,"value":1.00},{"index":1,"value":1.02},
        {"index":2,"value":1.04},{"index":3,"value":1.06},
        {"index":5,"value":1.10},{"index":6,"value":1.12},
        {"index":7,"value":1.14}]}' | pp

echo "# 2. Back-fill the late sample and correct sample 3"
curl -s -X POST "$API/readings" -H 'content-type: application/json' \
  -d '{"worker_id":"rec","readings":[{"index":4,"value":1.08}]}' | pp
curl -s -X POST "$API/readings" -H 'content-type: application/json' \
  -d '{"worker_id":"rec","corrections":true,
       "readings":[{"index":3,"value":1.065}]}' | pp

echo "# 3. Seal cutoff 7 -> one batch of targets 3..7"
curl -s -X POST "$API/seal" -H 'content-type: application/json' \
  -d '{"cutoff":7}' | pp

echo "# 4. Next segment 8..12 arrives; sample 4 is corrected again"
curl -s -X POST "$API/readings" -H 'content-type: application/json' \
  -d '{"worker_id":"rec","readings":[
        {"index":8,"value":1.16},{"index":9,"value":1.18},
        {"index":10,"value":1.20},{"index":11,"value":1.22},
        {"index":12,"value":1.24}]}' | pp
echo "#    a sealed index is refused in the new segment:"
curl -s -X POST "$API/readings" -H 'content-type: application/json' \
  -d '{"worker_id":"rec","readings":[{"index":4,"value":9.9}]}' | pp

echo "# 5. Claim/submit the sealed batch (lags came from the previous segment)"
JOB=$(curl -s -X POST "$API/claim" -H 'content-type: application/json' \
  -d '{"worker_id":"w","batch_id":"seal-000007"}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')
curl -s -X POST "$API/submit" -H 'content-type: application/json' \
  -d "{\"worker_id\":\"w\",\"job_id\":\"$JOB\"}" | pp

echo "# 6. Seal cutoff 12 -> targets 8..12 (lag 7 crosses the old cutoff)"
curl -s -X POST "$API/seal" -H 'content-type: application/json' \
  -d '{"cutoff":12}' | pp

echo "# 7. Segment 13..18 lacks 16 (no sample); failed seal keeps state"
curl -s -X POST "$API/readings" -H 'content-type: application/json' \
  -d '{"worker_id":"rec","readings":[
        {"index":13,"value":1.26},{"index":14,"value":1.28},
        {"index":15,"value":1.30},{"index":17,"value":1.34},
        {"index":18,"value":1.36}]}' >/dev/null
curl -s -X POST "$API/seal" -H 'content-type: application/json' \
  -d '{"cutoff":18,"simulate_failure":true}' | pp

echo "# 8. Segment re-opened: back-fill 16 and retry successfully"
curl -s -X POST "$API/readings" -H 'content-type: application/json' \
  -d '{"worker_id":"rec","readings":[{"index":16,"value":1.32}]}' | pp
curl -s -X POST "$API/seal" -H 'content-type: application/json' \
  -d '{"cutoff":18}' | pp

echo "# 9. Stream state and sealed batches"
curl -s "$API/stream" | pp
curl -s "$API/batches" | python3 -c '
import json,sys
for b in json.load(sys.stdin)["batches"]:
    if b["source"] == "stream":
        print(b["batch_id"], "size", b["size"],
              "targets", b["seal"]["target_sample_numbers"])'

echo "# 10. Re-sealing an already successful cutoff replays the original result"
curl -s -X POST "$API/seal" -H 'content-type: application/json' \
  -d '{"cutoff":18}' | pp
