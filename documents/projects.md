# Selected Projects

## CaveNote - Secure Digital Notebook (April 2026)
- Summary: A privacy-focused notebook with password-protected notes accessible through unique URLs, without user registration.
- Stack: React, JavaScript, Supabase, IndexedDB.
- Highlights: Client-side AES-256-GCM encryption with PBKDF2-SHA-256 key derivation; offline-first note management with IndexedDB synchronization; LSB image steganography for encrypted note embedding; TXT export.
- Impact: 93% average Lighthouse cold-load score (2.15s LCP) and 98% cached score (561ms LCP, 0ms TBT).

## PrimeVista - Full-Stack Video Streaming Platform (March 2026)
- Summary: A video streaming platform with video uploads, user authentication, role-based access control and responsive interfaces.
- Stack: React, Node.js, AWS, FFmpeg, HLS.js.
- Highlights: FFmpeg transcoding pipeline generating HLS streams at 360p, 480p and 720p, with adaptive bitrate streaming and manual quality selection.

## CropLeaf - AI-Based Crop Disease Detection (April 2025)
- Summary: A web app that classifies plant leaf diseases and gives confidence scores, severity estimates and treatment recommendations.
- Stack: Python, Django, TensorFlow, Keras, Pillow, PostgreSQL.
- Highlights: Custom CNN with 14.2M parameters trained on 31K+ images across 17 plant disease classes; REST APIs, user authentication and prediction history.
- Impact: 98% test accuracy. Received a Government of India copyright certificate.

## Agent Memory & Personalization Layer
- Summary: A persistent memory engine for LLM agents.
- Stack: Python, ChromaDB, SQLite, FastAPI, MCP, Groq (optional).
- Highlights: Memory deduplication, conflict resolution and decay.
