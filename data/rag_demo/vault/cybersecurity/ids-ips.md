---
id: cybersecurity-ids-ips
title: "Intrusion Detection and Prevention"
category: cybersecurity
tags:
  - ids
  - ips
  - detection
  - prevention
source: "Original educational summary"
references:
  - "NIST SP 800-94"
reviewed: 2026-11-30
---

# Intrusion Detection and Prevention

## Overview

An IDS monitors events or traffic and alerts about activity that may violate policy. An IPS can enforce blocking actions, often while operating inline.

## How it works

Detection uses signatures, protocol analysis, or behavior rules, each with blind spots and false positives. Inline prevention can stop some traffic but creates availability and tuning risks.

## Operational use and limitations

Define response ownership, tune against representative traffic, and test fail-open or fail-closed behavior. Treat an alert as a signal to investigate, not a verdict.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.