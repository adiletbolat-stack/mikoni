---
id: monitoring-netflow
title: "NetFlow and IP Flow Telemetry"
category: monitoring
tags:
  - netflow
  - flows
  - traffic-analysis
source: "Original educational summary"
references:
  - "IPFIX RFC 7011"
  - "Cisco NetFlow documentation"
reviewed: 2026-11-30
---

# NetFlow and IP Flow Telemetry

## Overview

NetFlow summarizes observed traffic in flow records using fields such as addresses, ports, protocol, timing, and packet or byte counters. It helps explain traffic patterns without storing every payload.

## How it works

Routers or probes export records to collectors. IPFIX standardizes flow export. Sampling, timeouts, exporter location, and template handling affect what can be inferred; flow data usually lacks application payload.

## Operational use and limitations

Use flow telemetry to identify unusual destinations, bandwidth shifts, scanning, and service dependencies. Correlate with DNS, identity, endpoint, and firewall logs; protect exporter paths and timestamps.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.