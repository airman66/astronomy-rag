"""Canonical record shape shared by import, cataloguing and retrieval."""

from app.corpus.records import Record, decode_record, read_record

__all__ = ["Record", "decode_record", "read_record"]
