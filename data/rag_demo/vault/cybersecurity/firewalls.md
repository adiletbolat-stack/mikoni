---
id: cybersecurity-firewalls
title: "Network Firewalls"
category: cybersecurity
tags:
  - firewall
  - network-policy
  - stateful
source: "Original educational summary"
references:
  - "NIST SP 800-41 Rev. 1"
reviewed: 2026-11-30
---

# Network Firewalls

## Overview

A firewall controls traffic between network zones according to an explicit policy. Rules may match addresses, ports, protocol, identity, application, or connection state.

## How it works

Stateless filters evaluate packets independently; stateful firewalls track flows and allow related return traffic. Firewalls enforce boundaries but cannot stop every threat, especially trusted or encrypted misuse.

## Operational use and limitations

Use a default-deny posture where practical, document owners and business purpose, review rules, and test change impact. Restrict management access and log decisions needed for investigation.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.