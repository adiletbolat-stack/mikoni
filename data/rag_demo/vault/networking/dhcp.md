---
id: networking-dhcp
title: "Dynamic Host Configuration Protocol"
category: networking
tags:
  - dhcp
  - addressing
  - leases
source: "Original educational summary"
references:
  - "RFC 2131: DHCP"
  - "RFC 2132: Options"
reviewed: 2026-11-30
---

# Dynamic Host Configuration Protocol

## Overview

DHCP automates delivery of an IP address, subnet, default router, and DNS resolvers. A lease grants time-bounded use of an address rather than a permanent identity.

## How it works

A common IPv4 exchange has a client discover service, a server offer parameters, the client request an offer, and the server acknowledge. Options carry more settings. DHCP configures clients; DNS resolves names.

## Operational use and limitations

For missing configuration, check VLAN scope, relay settings, address-pool exhaustion, and lease logs. Rogue DHCP servers can supply malicious gateway or resolver settings.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.