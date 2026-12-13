from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


BENCHMARK_DIR = Path(__file__).resolve().parent
SPLITS = ("development", "heldout_evaluation")
CATEGORIES = (
    "exact_match",
    "semantic_match",
    "paraphrase",
    "technical_terminology",
    "multi_document",
    "specific_detail",
    "ambiguous",
    "unanswerable",
)

TOPICS = (
    (
        "dev-exact-nimbus-threshold",
        "development",
        "exact_match",
        "In the Atlas project, what is the exact Nimbus-17 drain threshold, and how is it enforced?",
        "The gateway configuration gives the exact 45-second value; the rollout policy and change record explain the controller action and confirm the same setting.",
        (
            (
                "Nimbus-17 request draining",
                "Cedarline Transit Systems Atlas gateway sets Nimbus-17 drain_after_seconds to 45. On SIGTERM it removes the instance from new-stream selection, then allows existing requests to finish for that interval.",
            ),
            (
                "Atlas workload termination policy",
                "The Atlas rollout controller waits for readiness removal before sending SIGTERM. Nimbus-17's grace period is 45 seconds; the separate 60-second pod termination ceiling is only a final safety limit.",
            ),
            (
                "Nimbus-17 release record",
                "Release AT-418 confirms drain_after_seconds=45 for Nimbus-17. Operators verify that the active-stream count reaches zero before the controller completes the rollout.",
            ),
        ),
        ("dev-decoy-retry-batch", "dev-decoy-network-window"),
    ),
    (
        "dev-exact-offset-marker",
        "development",
        "exact_match",
        "Which Atlas replay checkpoint is identified by marker ATLAS-CP-731, and which offset does it store?",
        "The checkpoint record defines marker ATLAS-CP-731 and its offset; the replay procedure explains that the value is the committed cursor, not the latest received event.",
        (
            (
                "Atlas replay checkpoint register",
                "Checkpoint marker ATLAS-CP-731 records committed event offset 912044 for the northbound-fare stream. The marker is immutable after a replay begins.",
            ),
            (
                "Atlas replay procedure",
                "A replay starts from the committed cursor recorded in the checkpoint register. Received-but-uncommitted messages are intentionally read again; ATLAS-CP-731 therefore points to offset 912044.",
            ),
        ),
        ("dev-decoy-retry-batch",),
    ),
    (
        "dev-exact-readiness-probe",
        "development",
        "exact_match",
        "For Atlas's FareBridge service, what exact readiness path and success status does the probe require?",
        "The service probe specification gives the path and status; the deployment note distinguishes readiness from the liveness endpoint.",
        (
            (
                "FareBridge health endpoints",
                "Atlas FareBridge readiness is GET /readyz and returns HTTP 204 only after the fare-rule cache is loaded. GET /healthz is a liveness check and must not be used as the rollout readiness gate.",
            ),
            (
                "Atlas FareBridge rollout checklist",
                "Before shifting traffic, the controller polls FareBridge /readyz and requires status 204. A healthy /healthz response alone does not mean the service can process fare requests.",
            ),
        ),
        ("dev-decoy-network-window",),
    ),
    (
        "dev-semantic-resolver-expiry",
        "development",
        "semantic_match",
        "In the Atlas project, how long can a client still use a previous service address after it changes?",
        "The resolver policy states how long positive answers can remain cached; the service-discovery note explains that clients may continue using that cached address.",
        (
            (
                "Atlas resolver cache policy",
                "Atlas service discovery publishes a 75-second lifetime for positive name answers and 15 seconds for negative answers. A resolver may reuse a positive answer until its lifetime expires.",
            ),
            (
                "Atlas service address changes",
                "When an Atlas backend address changes, clients can continue connecting to the prior address while a resolver's cached answer remains valid. The configured positive cache lifetime is 75 seconds.",
            ),
        ),
        ("dev-decoy-network-window",),
    ),
    (
        "dev-semantic-latency-budget",
        "development",
        "semantic_match",
        "Which Atlas signal shows that fare requests are getting slower even though the service is still responding?",
        "The latency dashboard identifies the request percentile as the early warning; the on-call guide explains how to interpret it while availability remains healthy.",
        (
            (
                "Atlas FareBridge latency dashboard",
                "The FareBridge dashboard tracks p95 request duration separately from availability. A p95 above 280 milliseconds for ten minutes signals a latency regression even when requests still return successful responses.",
            ),
            (
                "Atlas latency triage guide",
                "If FareBridge remains available but riders report slow fare lookups, inspect the p95 duration panel before the error-rate panel. The alert threshold is 280 milliseconds sustained for ten minutes.",
            ),
        ),
        ("dev-decoy-retry-batch",),
    ),
    (
        "dev-semantic-failover",
        "development",
        "semantic_match",
        "How does Atlas decide that the backup event-ingest region should take over?",
        "The failover runbook specifies the lag trigger and hold period; the regional policy and drill record explain the target and operator confirmation.",
        (
            (
                "Atlas ingest regional failover",
                "The standby ingest region becomes eligible when consumer lag exceeds 18,000 events for three consecutive minutes. The controller does not switch regions on a single short spike.",
            ),
            (
                "Atlas regional operations policy",
                "For event ingestion, operators confirm lag on both regional dashboards before authorizing a move. The automated eligibility threshold is 18,000 events sustained for three minutes.",
            ),
            (
                "Atlas ingest failover drill",
                "The last Atlas failover drill held traffic in the standby region after the 18,000-event lag threshold persisted for three minutes, then verified offsets before resuming consumption.",
            ),
        ),
        ("dev-decoy-standby-snapshot", "dev-decoy-retry-batch"),
    ),
    (
        "dev-paraphrase-secret-refresh",
        "development",
        "paraphrase",
        "How can Atlas replace a service credential without restarting every FareBridge instance?",
        "The secret delivery note describes live file refresh; the credential procedure covers the overlap period and revocation sequence.",
        (
            (
                "Atlas live credential delivery",
                "FareBridge watches the mounted secret version and reloads credentials in place. The service does not need a process restart when the credential agent publishes a new version.",
            ),
            (
                "Atlas service credential rotation",
                "Keep the old credential valid for a ten-minute overlap after publishing its replacement. Confirm all FareBridge instances report the new version, then revoke the old credential.",
            ),
        ),
        ("dev-decoy-credential-reset", "dev-decoy-token-log"),
    ),
    (
        "dev-paraphrase-config-rollback",
        "development",
        "paraphrase",
        "If a new Atlas fare-rule configuration behaves badly, how do operators return to the last known-good version?",
        "The rollback procedure uses a signed prior version; the configuration record explains version pinning and validation after rollback.",
        (
            (
                "Atlas fare-rule rollback",
                "The controller can repin FareBridge to the previous signed fare-rule bundle. Operators stop promotion, select the last known-good bundle ID, and verify the fare calculation canary before restoring full traffic.",
            ),
            (
                "Atlas configuration version policy",
                "Every production fare-rule bundle is immutable and signed. Rollback changes the active bundle reference to an earlier verified version rather than editing the failed bundle in place.",
            ),
        ),
        ("dev-decoy-credential-reset",),
    ),
    (
        "dev-paraphrase-worker-drain",
        "development",
        "paraphrase",
        "How does Atlas let queued fare jobs finish before replacing a worker?",
        "The worker lifecycle document describes stopping new assignments and completing active jobs; the queue policy defines what happens if the grace period expires.",
        (
            (
                "Atlas fare worker replacement",
                "Before replacement, the scheduler marks a worker as draining so it receives no new fare jobs. The worker finishes its active job leases and reports an empty in-flight count before exit.",
            ),
            (
                "Atlas queue lease recovery",
                "If a draining worker exceeds its 90-second grace period, unfinished jobs return to the ready queue when their leases expire. A completed job is acknowledged and is not replayed.",
            ),
        ),
        ("dev-decoy-retry-batch",),
    ),
    (
        "dev-term-bloom-filter",
        "development",
        "technical_terminology",
        "What does Atlas's Bloom filter do for the fare-card lookup cache, and what is its false-positive rate?",
        "The cache design names the Bloom filter and its 0.6% false-positive rate; the lookup path clarifies that positives are checked against the backing store.",
        (
            (
                "Atlas fare-card cache design",
                "The Atlas fare-card cache uses a Bloom filter to avoid unnecessary backing-store reads for keys that are definitely absent. Its configured false-positive probability is 0.6 percent.",
            ),
            (
                "Atlas fare-card lookup path",
                "A Bloom-filter negative lets FareBridge skip the cache lookup; a positive only means the key may exist and must be checked in the backing store. The filter never authorizes a fare by itself.",
            ),
        ),
        ("dev-decoy-token-log",),
    ),
    (
        "dev-term-slo",
        "development",
        "technical_terminology",
        "What is the Atlas FareBridge monthly availability SLO, and how is its error budget interpreted?",
        "The SLO record gives the target and monthly budget; the reliability guide explains that the budget is consumed by eligible failed requests, not maintenance minutes.",
        (
            (
                "Atlas FareBridge service-level objective",
                "FareBridge's monthly availability SLO is 99.95 percent of eligible rider requests. The objective is measured over a calendar month and excludes only the explicitly documented synthetic probes.",
            ),
            (
                "Atlas reliability budget policy",
                "At a 99.95 percent monthly availability target, the error budget is the remaining eligible failed-request fraction. It is not a blanket allowance for planned downtime or ignored incidents.",
            ),
            (
                "Atlas reliability review",
                "The monthly FareBridge review compares eligible failed requests with the 99.95 percent SLO, then freezes risky releases if the remaining error budget is low.",
            ),
        ),
        ("dev-decoy-network-window",),
    ),
    (
        "dev-term-wal-checkpoint",
        "development",
        "technical_terminology",
        "When does Atlas's local fare audit database trigger a WAL checkpoint?",
        "The database settings give the page threshold and interval; the maintenance note describes the checkpoint's effect on the write-ahead log.",
        (
            (
                "Atlas fare audit database settings",
                "The local audit database requests a WAL checkpoint after 4,096 pages or 60 seconds, whichever occurs first. The checkpoint threshold is configurable only through the reviewed database profile.",
            ),
            (
                "Atlas audit storage maintenance",
                "A WAL checkpoint copies eligible committed pages into the main audit database file and can shorten the write-ahead log. It does not discard uncommitted transactions.",
            ),
        ),
        ("dev-decoy-standby-snapshot",),
    ),
    (
        "dev-multi-certificate-rotation",
        "development",
        "multi_document",
        "How does Atlas rotate the FareBridge TLS certificate without a trust gap, and how is the new chain verified?",
        "The certificate inventory, rollout order, and verification checklist each provide a necessary stage of the rotation.",
        (
            (
                "Atlas FareBridge certificate inventory",
                "FareBridge serves the api.atlas.cedarline.test identity from the Atlas internal certificate authority. The trust bundle is distributed to clients before a replacement leaf certificate is activated.",
            ),
            (
                "Atlas TLS certificate rollout",
                "Certificate rotation publishes the new trust bundle first, deploys the replacement leaf certificate to one canary instance, then rolls the remaining instances while the prior leaf remains valid.",
            ),
            (
                "Atlas certificate verification checklist",
                "After rotation, the probe verifies the hostname, validity interval, and complete chain to the Atlas internal trust anchor. A successful TCP connection alone does not confirm certificate validity.",
            ),
        ),
        ("dev-decoy-cache-mirror", "dev-decoy-network-window"),
    ),
    (
        "dev-multi-restore-drill",
        "development",
        "multi_document",
        "What are Atlas's fare-audit recovery objectives, and what must the restore drill verify before reopening writes?",
        "The recovery objective record supplies RPO and RTO; backup and drill procedures add isolation and restore-verification requirements.",
        (
            (
                "Atlas fare audit recovery objectives",
                "The Atlas audit service has a recovery point objective of 15 minutes and a recovery time objective of 90 minutes. These objectives apply to restoration of the committed ledger.",
            ),
            (
                "Atlas immutable backup procedure",
                "Fare-audit backups are copied to an isolated account with separate credentials. Operators verify the backup manifest and checksum before using it for a restore.",
            ),
            (
                "Atlas restore drill checklist",
                "A restore drill replays a sample ledger, checks transaction totals against the signed manifest, and confirms the 15-minute RPO and 90-minute RTO before writes are reopened.",
            ),
        ),
        ("dev-decoy-standby-snapshot",),
    ),
    (
        "dev-multi-network-diagnostic",
        "development",
        "multi_document",
        "How should an Atlas operator distinguish a blocked route from a slow FareBridge endpoint?",
        "The route diagnostic and service latency runbook cover different network layers; the investigation checklist ties their signals together.",
        (
            (
                "Atlas route diagnostics",
                "Atlas edge routers report the selected next hop and route age for the FareBridge service prefix. An absent route or an unexpected next hop indicates a network-path problem before application processing.",
            ),
            (
                "FareBridge endpoint latency",
                "A reachable FareBridge endpoint can still be slow. The service panel reports p95 processing duration, while the edge panel reports network route and round-trip signals.",
            ),
            (
                "Atlas network and service triage",
                "Check the selected route first, then compare edge round-trip time with FareBridge p95 processing time. A valid route with elevated service duration points to the application path rather than route selection.",
            ),
        ),
        ("dev-decoy-network-window", "dev-decoy-retry-batch"),
    ),
    (
        "dev-detail-retention-period",
        "development",
        "specific_detail",
        "For how many days does Atlas retain fare-validation decision logs before scheduled deletion?",
        "The retention schedule gives the exact period; the deletion procedure distinguishes ordinary decision logs from separately held incident evidence.",
        (
            (
                "Atlas fare decision-log retention",
                "Fare-validation decision logs are retained for 30 days, then deleted by the scheduled lifecycle job. The policy does not apply to records under an approved incident hold.",
            ),
            (
                "Atlas log lifecycle procedure",
                "The lifecycle job deletes eligible FareBridge decision logs after 30 days and records a deletion receipt. Incident-held records are excluded until the hold is released.",
            ),
        ),
        ("dev-decoy-token-log",),
    ),
    (
        "dev-detail-retry-curve",
        "development",
        "specific_detail",
        "What exact retry delays does Atlas use for transient fare-provider failures, and how many retries are allowed?",
        "The retry profile lists the sequence and cap; the provider adapter document explains which failures qualify and when retries stop.",
        (
            (
                "Atlas fare-provider retry profile",
                "Transient provider failures use delays of 2, 4, and 8 seconds, with at most three retries. The profile includes jitter and never retries a validated business rejection.",
            ),
            (
                "Atlas provider adapter behavior",
                "The adapter retries only timeouts and selected upstream-unavailable responses. It stops after the third retry, using the configured 2-second, 4-second, and 8-second backoff sequence.",
            ),
            (
                "Atlas retry operations note",
                "Operators should not raise the three-retry cap to mask a provider outage. The final 8-second attempt is followed by a visible failure state for the fare request.",
            ),
        ),
        ("dev-decoy-retry-batch", "dev-decoy-credential-reset"),
    ),
    (
        "dev-detail-alert-window",
        "development",
        "specific_detail",
        "How long must Atlas's FareBridge error rate stay elevated before the page fires?",
        "The alert definition gives the exact rolling window and threshold; the paging guide clarifies that a single brief burst does not trigger it.",
        (
            (
                "Atlas FareBridge error alert",
                "The page fires when the five-minute rolling error rate exceeds 2 percent for three consecutive evaluations. A single short evaluation above 2 percent is not sufficient.",
            ),
            (
                "Atlas on-call paging guide",
                "The FareBridge error alert requires three consecutive evaluations over the 2-percent threshold in the five-minute rolling window before paging the primary responder.",
            ),
        ),
        ("dev-decoy-network-window",),
    ),
    (
        "dev-ambiguous-mirror",
        "development",
        "ambiguous",
        "In the Atlas project, what does the mirror show?",
        "Mirror can mean the artifact registry mirror or a network traffic mirror here. Both sources explain a plausible meaning, so the query is intentionally ambiguous and both documents are judged relevant.",
        (
            (
                "Atlas package registry mirror",
                "The Atlas package mirror caches approved container and library artifacts from the internal registry. It mirrors artifact versions and signatures, not live service traffic.",
            ),
            (
                "Atlas traffic mirror",
                "The Atlas edge traffic mirror copies selected packet metadata to the observability collector for troubleshooting. It does not cache software packages or serve artifacts.",
            ),
        ),
        ("dev-decoy-network-window", "dev-decoy-token-log"),
    ),
    (
        "dev-ambiguous-token-lifetime",
        "development",
        "ambiguous",
        "How long does an Atlas token last?",
        "Atlas has distinct service-session and audit-export tokens. Both records are relevant because the query omits the token purpose and cannot select one lifetime.",
        (
            (
                "Atlas FareBridge session token",
                "FareBridge service-session tokens expire 20 minutes after issuance. The gateway refreshes them using the workload identity before expiry.",
            ),
            (
                "Atlas audit export token",
                "The read-only audit-export token is valid for 12 hours and is scoped to one export job. It is not the short-lived FareBridge session credential.",
            ),
        ),
        ("dev-decoy-token-log", "dev-decoy-credential-reset"),
    ),
    (
        "dev-ambiguous-standby",
        "development",
        "ambiguous",
        "When does the Atlas standby take over?",
        "The term standby could refer to the audit replica or the ingest region. Each document defines a different takeover condition, and the query gives no subsystem context.",
        (
            (
                "Atlas audit standby promotion",
                "The audit database standby may be promoted only after the primary fails health checks for two minutes and the operator confirms the replica is within the approved recovery point.",
            ),
            (
                "Atlas ingest standby activation",
                "The standby ingest region becomes eligible after consumer lag exceeds 18,000 events for three consecutive minutes. Regional activation still requires the documented offset check.",
            ),
        ),
        ("dev-decoy-standby-snapshot", "dev-decoy-retry-batch"),
    ),
    (
        "hold-exact-pulse-threshold",
        "heldout_evaluation",
        "exact_match",
        "For Meridian PulseWatch, what exact rate triggers incident PULSE-442, and over what interval?",
        "The incident record gives the rate and interval; the alert specification and response note confirm how the threshold is evaluated.",
        (
            (
                "Meridian PulseWatch alert specification",
                "PulseWatch raises the PULSE-442 condition when failed sensor batches exceed 4 per minute for five consecutive minutes. A single minute above the threshold is recorded but does not page.",
            ),
            (
                "Meridian PULSE-442 incident record",
                "Incident PULSE-442 was opened after the failed-batch rate remained above 4 per minute for five consecutive minutes on the Meridian sensor gateway.",
            ),
            (
                "Meridian PulseWatch response note",
                "Responders verify the five-minute sequence and the 4-failures-per-minute threshold before classifying a PulseWatch event as PULSE-442.",
            ),
        ),
        ("hold-decoy-timeout-batch", "hold-decoy-canary-alarm"),
    ),
    (
        "hold-exact-stream-identity",
        "heldout_evaluation",
        "exact_match",
        "What Meridian telemetry source is assigned stream ID M-STREAM-208, and which event field is its deduplication key?",
        "The stream catalog identifies M-STREAM-208 and its source; the ingestion contract names the deduplication key and distinguishes it from a transport sequence.",
        (
            (
                "Meridian stream catalog",
                "Stream ID M-STREAM-208 belongs to the harbor gate occupancy counters. The source emits one occupancy snapshot per gate every 30 seconds.",
            ),
            (
                "Meridian event deduplication contract",
                "Harbor gate events use gate_id plus sample_timestamp as the deduplication key. The transport sequence number is diagnostic and may change when a batch is replayed.",
            ),
        ),
        ("hold-decoy-quorum-ack",),
    ),
    (
        "hold-exact-rack-reserve",
        "heldout_evaluation",
        "exact_match",
        "How many spare nodes does Meridian reserve for the DockSense ingestion rack, and where is that reserve recorded?",
        "The rack inventory states the exact spare count; the capacity plan explains the reserve's purpose and source of record.",
        (
            (
                "Meridian DockSense rack inventory",
                "The DockSense ingestion rack reserves exactly three powered spare nodes. The inventory labels them DS-RSV-1 through DS-RSV-3.",
            ),
            (
                "Meridian DockSense capacity plan",
                "Three spare nodes are held outside the active DockSense worker pool so a failed rack node can be replaced without waiting for procurement. The rack inventory is the authoritative count.",
            ),
        ),
        ("hold-decoy-timeout-batch",),
    ),
    (
        "hold-semantic-backpressure",
        "heldout_evaluation",
        "semantic_match",
        "What should Meridian do when sensor events arrive faster than the harbor analytics service can process them?",
        "The stream flow-control policy describes slowing upstream publishers; the incident guide explains the buffer signal and safe response.",
        (
            (
                "Meridian stream flow control",
                "When analytics consumption falls behind, the Meridian broker applies backpressure by reducing publisher credits as the buffer approaches 80 percent capacity. Events remain queued rather than being silently dropped.",
            ),
            (
                "Meridian buffer saturation response",
                "At 80 percent buffer occupancy, responders check consumer health and confirm publisher credits are decreasing. They do not raise the queue limit as the first response to sustained lag.",
            ),
            (
                "Meridian analytics lag playbook",
                "If harbor analytics cannot keep up with incoming sensor events, use broker flow control to slow publishers and preserve queued events while the consumer recovers.",
            ),
        ),
        ("hold-decoy-quorum-ack", "hold-decoy-timeout-batch"),
    ),
    (
        "hold-semantic-dashboard-identity",
        "heldout_evaluation",
        "semantic_match",
        "How can a reader tell the Meridian harbor dashboard is the genuine service rather than an impostor?",
        "The certificate document explains hostname identity and chain validation; the client trust guide describes which roots are accepted and how expiry is handled.",
        (
            (
                "Meridian harbor dashboard TLS identity",
                "The Meridian harbor dashboard presents a TLS certificate whose subject alternative names include dashboard.meridian.cedarline.test. A browser validates the requested hostname, validity interval, and signature chain before trusting that identity.",
            ),
            (
                "Meridian client trust bundle",
                "Managed Meridian clients trust dashboard certificates only when their chain reaches the Cedarline internal root in the current trust bundle. Expired leaves and mismatched hostnames must be rejected, even if the server responds.",
            ),
        ),
        ("hold-decoy-mirror-capture", "hold-decoy-canary-alarm"),
    ),
    (
        "hold-semantic-cold-archive",
        "heldout_evaluation",
        "semantic_match",
        "Where does Meridian keep older harbor telemetry that is rarely queried but must still be retained?",
        "The archive tier policy describes the lower-cost storage class; the retrieval note explains that data remains restorable but is not online query storage.",
        (
            (
                "Meridian telemetry archive tiers",
                "Meridian moves harbor telemetry older than 180 days into the cold archive tier. The tier is encrypted and retained for seven years under the operations record schedule.",
            ),
            (
                "Meridian archive retrieval procedure",
                "Cold-tier telemetry is not available for interactive dashboards. An approved restore request stages the selected date range back into the query tier, normally within four hours.",
            ),
        ),
        ("hold-decoy-timeout-batch",),
    ),
    (
        "hold-paraphrase-maintenance-window",
        "heldout_evaluation",
        "paraphrase",
        "When may Meridian apply planned firmware changes to DockSense without interrupting the morning harbor shift?",
        "The change calendar gives the permitted local window; the deployment procedure covers notice and staged verification.",
        (
            (
                "Meridian DockSense maintenance calendar",
                "Planned DockSense firmware work is permitted from 01:00 to 03:00 local harbor time on Tuesdays. Changes outside that window require an operations director's exception.",
            ),
            (
                "Meridian firmware change procedure",
                "The Tuesday 01:00-03:00 local window is reserved for planned DockSense firmware updates. Notify harbor operations 24 hours ahead and verify one pier before continuing.",
            ),
            (
                "Meridian harbor shift protection",
                "The morning harbor shift begins at 05:00 local time. The approved firmware window ends by 03:00, leaving time to validate DockSense before the shift starts.",
            ),
        ),
        ("hold-decoy-timeout-batch", "hold-decoy-route-lease"),
    ),
    (
        "hold-paraphrase-temporary-access",
        "heldout_evaluation",
        "paraphrase",
        "How can a Meridian technician receive short-term elevated access for one approved repair and lose it automatically afterward?",
        "The just-in-time access policy defines the approval and expiry; the identity procedure covers automatic removal and audit evidence.",
        (
            (
                "Meridian just-in-time repair access",
                "A technician requests an incident-linked elevation with a named system and reason. A duty manager approves the request, which expires after 30 minutes unless explicitly renewed.",
            ),
            (
                "Meridian temporary privilege lifecycle",
                "The identity broker removes temporary repair privileges automatically at expiry and writes the approver, scope, and end time to the access audit log.",
            ),
        ),
        ("hold-decoy-quorum-ack", "hold-decoy-route-lease"),
    ),
    (
        "hold-paraphrase-canary-rollout",
        "heldout_evaluation",
        "paraphrase",
        "How does Meridian check a new harbor-api release on a small amount of real traffic before serving everyone?",
        "The rollout policy describes the limited initial traffic; the promotion gate specifies the observation period and rollback condition.",
        (
            (
                "Meridian harbor-api staged rollout",
                "A new harbor-api version first receives 5 percent of production traffic on the canary pool. The remaining traffic stays on the previous stable version during observation.",
            ),
            (
                "Meridian release promotion gate",
                "Keep the harbor-api canary at 5 percent for 20 minutes. Promote only if error rate and p95 latency remain within the release guardrails; otherwise route traffic back to the stable version.",
            ),
        ),
        ("hold-decoy-canary-alarm", "hold-decoy-canary-alarm-copy"),
    ),
    (
        "hold-term-bgp-reflector",
        "heldout_evaluation",
        "technical_terminology",
        "What role does the BGP route reflector serve in Meridian's pier network, and what does it not change?",
        "The network design defines the route reflector's control-plane role; the routing note distinguishes propagation from forwarding behavior.",
        (
            (
                "Meridian pier BGP design",
                "Meridian uses a BGP route reflector to distribute learned routes among pier routers without requiring a full mesh of peer sessions. The reflector reduces control-plane session count.",
            ),
            (
                "Meridian route propagation note",
                "A route reflector propagates BGP reachability information; it does not forward user packets or alter the selected next hop by itself. Forwarding remains a data-plane function of the routers.",
            ),
        ),
        ("hold-decoy-route-lease",),
    ),
    (
        "hold-term-idempotency-key",
        "heldout_evaluation",
        "technical_terminology",
        "How does Meridian's idempotency key prevent a replayed berth-reservation request from creating a second reservation?",
        "The API contract explains key scope and duplicate response; the persistence note defines how long the key is retained.",
        (
            (
                "Meridian reservation idempotency contract",
                "Each berth-reservation request carries an idempotency key scoped to the caller. Reusing the key with the same payload returns the original reservation instead of creating another.",
            ),
            (
                "Meridian reservation key retention",
                "The reservation service retains idempotency keys and their result references for 48 hours. A reused key with a different payload is rejected for review.",
            ),
        ),
        ("hold-decoy-quorum-ack", "hold-decoy-timeout-batch"),
    ),
    (
        "hold-term-quorum",
        "heldout_evaluation",
        "technical_terminology",
        "What quorum is required before Meridian commits a berth-ledger update, and what happens if quorum is lost?",
        "The consensus profile gives the voting requirement; the write policy explains the behavior when fewer voters are available.",
        (
            (
                "Meridian berth-ledger consensus profile",
                "The berth ledger uses five voting replicas and requires a quorum of three to commit an update. A leader cannot acknowledge a write using only its local copy.",
            ),
            (
                "Meridian quorum-loss policy",
                "If fewer than three of the five berth-ledger voters are reachable, writes pause until quorum returns. The service continues serving the last committed read-only view.",
            ),
            (
                "Meridian ledger recovery note",
                "After quorum is restored, the elected leader reconciles committed entries before accepting new berth updates. Uncommitted proposals are not reported as successful reservations.",
            ),
        ),
        ("hold-decoy-quorum-ack",),
    ),
    (
        "hold-multi-regional-failover",
        "heldout_evaluation",
        "multi_document",
        "What must Meridian verify before moving harbor telemetry from the east region to the west region?",
        "The regional runbook defines the trigger; replication and validation documents specify the data-safety checks and post-switch confirmation.",
        (
            (
                "Meridian regional failover trigger",
                "The west region is considered for takeover when east-region ingestion is unavailable for four minutes or longer. The incident commander records the trigger and declares the target region.",
            ),
            (
                "Meridian telemetry replication status",
                "Before switching, compare the west replica's last committed event sequence with the east region's published watermark. The permitted lag is at most 90 seconds.",
            ),
            (
                "Meridian regional cutover checklist",
                "After the 90-second replication-lag check passes, redirect telemetry writers to west and verify new event IDs and dashboard freshness before closing the failover action.",
            ),
        ),
        ("hold-decoy-route-lease", "hold-decoy-timeout-batch"),
    ),
    (
        "hold-multi-change-approval",
        "heldout_evaluation",
        "multi_document",
        "Which approvals and evidence are required before Meridian changes berth-allocation policy in production?",
        "The policy defines required approvers; the change workflow and audit record describe the evidence and post-change validation.",
        (
            (
                "Meridian berth policy approval matrix",
                "A production berth-allocation policy change requires approval from both the harbor operations lead and the service owner. The requester cannot approve their own change.",
            ),
            (
                "Meridian policy change workflow",
                "Attach a dry-run comparison, rollback reference, and affected-pier list to the change request before the two approvals are recorded.",
            ),
            (
                "Meridian post-change evidence",
                "After policy publication, retain the signed policy version and a sample allocation comparison in the change record. Confirm the new version is visible to every active allocation worker.",
            ),
        ),
        ("hold-decoy-canary-alarm", "hold-decoy-route-lease"),
    ),
    (
        "hold-multi-audit-provenance",
        "heldout_evaluation",
        "multi_document",
        "How can an auditor trace a Meridian harbor-api policy decision back to its source, approver, and deployed version?",
        "The decision log, approval record, and release inventory provide distinct pieces of provenance needed to trace the decision end to end.",
        (
            (
                "Meridian policy decision log",
                "Each harbor-api policy decision records the policy identifier, decision timestamp, and source request ID. The log does not itself contain the approver's identity.",
            ),
            (
                "Meridian approval record",
                "The change system stores the requester, required approvers, signed approval time, and the immutable policy version approved for release.",
            ),
            (
                "Meridian deployed version inventory",
                "The deployment inventory maps each harbor-api instance to its active policy version and release ID, allowing an auditor to compare runtime state with the signed approval.",
            ),
        ),
        ("hold-decoy-timeout-batch",),
    ),
    (
        "hold-detail-request-timeout",
        "heldout_evaluation",
        "specific_detail",
        "What is Meridian harbor-api's exact upstream timeout before it returns a retryable gateway error?",
        "The API profile gives the exact timeout; the error contract explains the response and distinguishes it from the caller timeout.",
        (
            (
                "Meridian harbor-api upstream profile",
                "The harbor-api upstream request timeout is 2.5 seconds. When that deadline expires, the gateway returns retryable status 504 if the request has not already been committed.",
            ),
            (
                "Meridian gateway error contract",
                "A 504 from harbor-api means the upstream deadline expired at 2.5 seconds. The client timeout is configured separately and must not be interpreted as the server's upstream timeout.",
            ),
        ),
        ("hold-decoy-timeout-batch", "hold-decoy-quorum-ack"),
    ),
    (
        "hold-detail-sensor-cutoff",
        "heldout_evaluation",
        "specific_detail",
        "At what battery level does Meridian mark a DockSense sensor as low-power, and when is its next report due?",
        "The sensor profile gives the battery threshold; the reporting schedule states the next-report interval after the low-power flag.",
        (
            (
                "Meridian DockSense low-power profile",
                "DockSense marks a sensor low-power when its estimated battery falls below 18 percent. The status is advisory and does not immediately disable the sensor.",
            ),
            (
                "Meridian low-power reporting schedule",
                "After a DockSense sensor enters low-power state below 18 percent, it reports health every 10 minutes instead of every 2 minutes until serviced or recharged.",
            ),
            (
                "Meridian sensor service checklist",
                "Service staff prioritize DockSense devices below the 18-percent threshold and confirm the 10-minute low-power heartbeat before replacing a battery.",
            ),
        ),
        ("hold-decoy-canary-alarm",),
    ),
    (
        "hold-detail-telemetry-window",
        "heldout_evaluation",
        "specific_detail",
        "How many days of Meridian harbor telemetry remain in the online query tier before archival?",
        "The lifecycle schedule gives the exact age; the storage policy distinguishes online retention from longer-term cold retention.",
        (
            (
                "Meridian online telemetry retention",
                "Harbor telemetry remains in the online query tier for 180 days. The lifecycle job moves older partitions into the cold archive tier.",
            ),
            (
                "Meridian telemetry lifecycle policy",
                "The 180-day online period supports operational dashboards and investigations. Cold-archive retention is seven years and does not extend interactive query availability.",
            ),
        ),
        ("hold-decoy-timeout-batch",),
    ),
    (
        "hold-ambiguous-mirror",
        "heldout_evaluation",
        "ambiguous",
        "What does the mirror do in the Meridian project?",
        "Mirror refers either to the BGP route reflector or to the packet-capture mirror in this corpus. Both documents explain a plausible meaning; the query lacks enough context to choose one.",
        (
            (
                "Meridian route-reflector mirror",
                "The Meridian route-reflector service mirrors selected BGP reachability updates between pier routers. It distributes control-plane routes and does not copy packet payloads.",
            ),
            (
                "Meridian packet mirror",
                "The harbor packet mirror copies selected traffic metadata to the diagnostic collector. It does not distribute BGP routes or change forwarding behavior.",
            ),
        ),
        ("hold-decoy-route-lease", "hold-decoy-canary-alarm"),
    ),
    (
        "hold-ambiguous-lease",
        "heldout_evaluation",
        "ambiguous",
        "How long is the Meridian lease?",
        "The corpus contains a DockSense address lease and a berth-equipment lease. Both are plausible interpretations of the unqualified word, so both relevant records are labeled.",
        (
            (
                "Meridian DockSense address lease",
                "DockSense devices receive a network address lease for 8 hours and renew it when half the interval has elapsed.",
            ),
            (
                "Meridian berth equipment lease",
                "Portable berth-sensor calibration kits are leased to a pier team for 14 days. The equipment lease is tracked by asset tag and is unrelated to network addressing.",
            ),
            (
                "Meridian lease terminology note",
                "Operations documents use lease for both temporary network address assignment and physical calibration-kit checkout. Requests should name the subsystem when a single duration is required.",
            ),
        ),
        ("hold-decoy-route-lease", "hold-decoy-timeout-batch"),
    ),
    (
        "hold-ambiguous-canary",
        "heldout_evaluation",
        "ambiguous",
        "What does the Meridian canary monitor?",
        "Canary can refer to a staged API release or a sensor alarm channel. Both sources describe actual Meridian canaries, and the query does not disambiguate.",
        (
            (
                "Meridian harbor-api canary",
                "The harbor-api canary receives 5 percent of live traffic during a 20-minute release observation. Error rate and p95 latency determine whether the version is promoted.",
            ),
            (
                "Meridian canary sensor alarm",
                "The canary alarm channel monitors a designated DockSense reference sensor for missing heartbeats and calibration drift. It is not the harbor-api release pool.",
            ),
        ),
        ("hold-decoy-canary-alarm", "hold-decoy-timeout-batch"),
    ),
)

HARD_NEGATIVES = (
    (
        "dev-decoy-cache-mirror",
        "development",
        "Atlas cache mirror diagnostics",
        "The Atlas package cache mirrors signed library artifacts. The packet mirror is a separate edge diagnostic feed; neither mirror changes FareBridge credentials or routing.",
    ),
    (
        "dev-decoy-token-log",
        "development",
        "Atlas token log redaction",
        "Atlas audit logs redact token values and retain request identifiers for 30 days. The log record is not an authentication token and does not define token expiry.",
    ),
    (
        "dev-decoy-standby-snapshot",
        "development",
        "Atlas standby snapshot schedule",
        "The audit standby receives database snapshots every 15 minutes. A recent snapshot alone does not authorize promotion or determine the event-ingest regional failover threshold.",
    ),
    (
        "dev-decoy-credential-reset",
        "development",
        "Atlas manual credential reset",
        "A manual credential reset invalidates a single compromised operator password. It is different from rotating a service credential while FareBridge instances remain online.",
    ),
    (
        "dev-decoy-retry-batch",
        "development",
        "Atlas batch retry schedule",
        "The nightly reconciliation batch retries at 30-minute intervals for up to six hours. This schedule does not apply to FareBridge provider requests or worker drain grace periods.",
    ),
    (
        "dev-decoy-network-window",
        "development",
        "Atlas network maintenance window",
        "Atlas edge-router maintenance is allowed on Sundays from 02:00 to 04:00. This window is unrelated to FareBridge latency alerts, service certificate checks, or request draining.",
    ),
    (
        "hold-decoy-mirror-capture",
        "heldout_evaluation",
        "Meridian mirror capture limits",
        "The packet mirror copies selected harbor traffic metadata for diagnosis. The artifact cache mirror serves signed packages; neither controls route reflection or canary traffic allocation.",
    ),
    (
        "hold-decoy-route-lease",
        "heldout_evaluation",
        "Meridian route lease and neighbor expiry",
        "The pier gateway expires an inactive neighbor entry after 300 seconds. This route-adjacency timer is not a DockSense address lease or a physical equipment checkout period.",
    ),
    (
        "hold-decoy-canary-alarm",
        "heldout_evaluation",
        "Meridian canary alarm channel",
        "The reference canary sensor reports every 60 seconds and pages after three missed heartbeats. This alert channel is distinct from the harbor-api staged release canary.",
    ),
    (
        "hold-decoy-quorum-ack",
        "heldout_evaluation",
        "Meridian quorum acknowledgement log",
        "The ledger records acknowledgements from voting replicas for audit. The log does not change the three-of-five quorum requirement or define reservation idempotency.",
    ),
    (
        "hold-decoy-timeout-batch",
        "heldout_evaluation",
        "Meridian batch export timeout",
        "The nightly export worker has a 20-minute batch deadline. That limit is unrelated to the 2.5-second harbor-api upstream timeout or the DockSense reporting interval.",
    ),
    (
        "hold-decoy-canary-alarm-copy",
        "heldout_evaluation",
        "Meridian canary alarm copy",
        "A duplicate canary alert is suppressed for ten minutes after the first page. Alert suppression does not describe the 20-minute harbor-api release observation period.",
    ),
)

UNANSWERABLE = (
    (
        "dev-unanswerable-orbit-schedule",
        "development",
        "What is Atlas's orbital imaging schedule for the lunar relay?",
        "No Atlas or Cedarline document describes spacecraft, lunar relays, or orbital imaging.",
        ("dev-decoy-network-window",),
    ),
    (
        "dev-unanswerable-payroll-export",
        "development",
        "Which Atlas endpoint exports employee payroll balances to a tax agency?",
        "The corpus contains no payroll system, employee balance data, or tax-agency export endpoint.",
        ("dev-decoy-token-log",),
    ),
    (
        "dev-unanswerable-clinical-dose",
        "development",
        "What medication dose does Atlas recommend for motion sickness?",
        "No corpus document gives medical or medication advice; Atlas entries concern transit software and operations.",
        ("dev-decoy-retry-batch",),
    ),
    (
        "hold-unanswerable-satellite-image",
        "heldout_evaluation",
        "Which Meridian process classifies images from a polar-orbiting weather satellite?",
        "The held-out corpus contains harbor operations and telemetry but no satellite-imagery processing system.",
        ("hold-decoy-mirror-capture",),
    ),
    (
        "hold-unanswerable-tax-record",
        "heldout_evaluation",
        "Where does Meridian store passenger income-tax returns?",
        "No document describes passenger tax returns or a tax-record repository.",
        ("hold-decoy-timeout-batch",),
    ),
    (
        "hold-unanswerable-clinical-trial",
        "heldout_evaluation",
        "What is Meridian's clinical-trial enrollment target for the new vaccine?",
        "The corpus has no clinical-trial, vaccine, or enrollment information.",
        ("hold-decoy-canary-alarm",),
    ),
)


def build_benchmark() -> tuple[dict[str, Any], dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []

    for query_id, split, category, query_text, rationale, evidence, negatives in TOPICS:
        relevant_ids: list[str] = []
        for index, (title, content) in enumerate(evidence, start=1):
            document_id = f"{query_id}-e{index}"
            relevant_ids.append(document_id)
            documents.append(
                {
                    "document_id": document_id,
                    "split": split,
                    "topic_id": query_id,
                    "role": "evidence",
                    "title": title,
                    "path": f"{split}/{query_id}/{document_id}.md",
                    "content": content,
                }
            )
        queries.append(
            {
                "query_id": query_id,
                "split": split,
                "topic_id": query_id,
                "category": category,
                "query": f"Project context: {query_text}",
                "relevant_document_ids": relevant_ids,
                "hard_negative_document_ids": list(negatives),
                "judgment_rationale": rationale,
            }
        )

    for document_id, split, title, content in HARD_NEGATIVES:
        documents.append(
            {
                "document_id": document_id,
                "split": split,
                "topic_id": document_id,
                "role": "hard_negative",
                "title": title,
                "path": f"{split}/hard_negatives/{document_id}.md",
                "content": content,
            }
        )

    for query_id, split, query_text, rationale, negatives in UNANSWERABLE:
        queries.append(
            {
                "query_id": query_id,
                "split": split,
                "topic_id": query_id,
                "category": "unanswerable",
                "query": f"Project context: {query_text}",
                "relevant_document_ids": [],
                "hard_negative_document_ids": list(negatives),
                "judgment_rationale": rationale,
            }
        )

    documents.sort(key=lambda item: item["document_id"])
    queries.sort(key=lambda item: item["query_id"])
    corpus = {
        "schema_version": 1,
        "benchmark": "advanced_rag_v2",
        "description": (
            "Deterministic synthetic technical knowledge corpus for Cedarline "
            "Transit Systems; development and held-out project topics are isolated."
        ),
        "documents": documents,
    }
    judgments = {
        "schema_version": 1,
        "benchmark": "advanced_rag_v2",
        "description": (
            "Fixed, manually authored relevance labels and preassigned query splits."
        ),
        "categories": list(CATEGORIES),
        "queries": queries,
    }
    return corpus, judgments


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create the fixed local Advanced RAG v2 synthetic dataset."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    corpus, judgments = build_benchmark()
    outputs = {
        BENCHMARK_DIR / "corpus.json": corpus,
        BENCHMARK_DIR / "queries.json": judgments,
    }

    if args.check:
        for path, expected in outputs.items():
            actual = json.loads(path.read_text(encoding="utf-8"))
            if actual != expected:
                raise ValueError(f"Dataset file differs from its fixed source: {path}")
        print("Dataset files match the deterministic authoring source.")
        return 0

    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing benchmark inputs: "
            + ", ".join(str(path) for path in existing)
        )
    for path, data in outputs.items():
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(f"Created {len(corpus['documents'])} documents and {len(judgments['queries'])} queries.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
