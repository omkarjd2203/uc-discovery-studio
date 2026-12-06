"""Community Cloud entrypoint for the existing Streamlit UI."""
import os
import streamlit as st

os.environ["UC_CLOUD"] = "1"
os.environ["UC_PUBLIC"] = "1"

try:
    for setting in ("UC_HOSTED_CHAT_URL","UC_HOSTED_CHAT_MODEL","UC_HOSTED_CHAT_API_KEY"):
        value=st.secrets.get(setting)
        if isinstance(value,str):
            os.environ.setdefault(setting,value)
except FileNotFoundError:
    pass

from research_platform import main

main()

