#!/usr/bin/env python3
"""Centralized application settings loaded from a unified runtime config source."""

from app.config.runtime import AppSettings, get_settings

__all__ = ['AppSettings', 'get_settings']
