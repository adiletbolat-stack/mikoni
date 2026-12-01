---
id: networking-osi
title: "OSI Reference Model"
category: networking
tags:
  - osi
  - layers
  - troubleshooting
source: "Original educational summary"
references:
  - "ISO/IEC 7498-1"
reviewed: 2026-11-30
---

# OSI Reference Model

## Overview

The OSI reference model groups communication functions into physical, data link, network, transport, session, presentation, and application layers. It is a conceptual teaching and troubleshooting framework, not a requirement that every product implement seven separate modules.

## How it works

Each layer offers services above and relies on the layer below. Ethernet framing is mainly data link; IP routing is network; TCP and UDP are transport; DNS and HTTP are application protocols. Real protocols can cross these conceptual boundaries.

## Operational use and limitations

Troubleshoot link state and addressing before application behavior. A failed request may originate at several layers, so the model narrows hypotheses but does not identify a fault by itself.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.