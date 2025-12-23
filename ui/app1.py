"""
Streamlit UI - Push-only client for Sokoban Solver API
"""

import os
import requests
import streamlit as st

st.set_page_config(
    page_title="Sokoban Solver",
    page_icon="📦",
    layout="wide",
)

API_URL = os.getenv("API_URL", "http://localhost:8000")


def main():
    if "level_input" not in st.session_state:
        st.session_state.level_input = ""
    if "solve_result" not in st.session_state:
        st.session_state.solve_result = None

    st.markdown(
        """
        <div style='background:rgba(255,255,255,0.06);border-radius:16px;padding:16px 18px;border:1px solid rgba(255,255,255,0.10)'>
            <div style='font-weight:700;font-size:22px'>📦 Sokoban AI Solver</div>
            <div style='opacity:0.7'>Push-only view (no walk steps)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # API status
    try:
        r = requests.get(f"{API_URL}", timeout=5)
        online = r.status_code == 200
    except Exception:
        online = False

    st.write(f"API status: {'🟢 Online' if online else '🔴 Offline'}")

    # Sidebar
    with st.sidebar:
        st.header("📚 How It Works")
        st.write(
            "1. Paste a Sokoban level\n"
            "2. Choose solver type\n"
            "3. Click **Solve with AI**\n"
            "4. View push sequence (no animation)"
        )

        st.divider()
        st.subheader("📝 Examples")

        if st.button("Microban Example 1"):
            st.session_state.level_input = """####
#. #
#  ###
#*@  #
#  $ #
#  ###
####"""

        if st.button("Microban Example 2"):
            st.session_state.level_input = """#####
#   #
# $ #
# $$#
#. .###
#@+   #
#######"""

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("🎯 Puzzle Input")
        level_txt = st.text_area(
            "Paste your Sokoban level",
            value=st.session_state.get("level_input", ""),
            height=260,
            help="Use: # wall, @ player, $ box, . goal, * box on goal",
        )

        st.subheader("🔧 Solver Type")
        solver_type = st.radio(
            "Choose solving strategy:",
            options=["plateau-llm", "llm-wa"],
            format_func=lambda x: (
                "Plateau-Adaptive LLM" if x == "plateau-llm" else "Always-LLM WA*"
            ),
            help="plateau-llm: adaptive LLM usage; llm-wa: LLM at every plateau step",
        )

        if not online:
            st.error("⚠️ API offline. Start backend, then refresh.")
        elif st.button("🧠 Solve with AI", type="primary", use_container_width=True):
            with st.spinner("Solving..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/solve",
                        json={
                            "level": level_txt,
                            "max_time": 600,
                            "solver_type": solver_type,
                        },
                        timeout=650,
                    )
                except Exception as e:
                    st.error(f"Connection error: {e}")
                    return

                if resp.status_code != 200:
                    st.error(f"API error: {resp.status_code} - {resp.text}")
                    return

                st.session_state.solve_result = resp.json()
                st.rerun()

    with col2:
        st.subheader("📊 Result")

        res = st.session_state.get("solve_result")
        if not res:
            st.info("👈 Enter a puzzle and click **Solve with AI**.")
            return

        if res.get("solved"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Status", "✅ SOLVED")
            with c2:
                st.metric("Pushes", res.get("total_pushes", 0))
            with c3:
                st.metric("Time (s)", res.get("time_seconds", 0.0))

            st.success(
                f"🔍 {res.get('expansions', 0)} expansions | "
                f"🤖 {res.get('llm_calls', 0)} LLM calls | "
                f"🧠 {res.get('solver_type', 'N/A')}"
            )

            st.divider()
            st.subheader("📋 Initial State")
            st.code(res.get("initial_state", ""), language="text")

            st.divider()
            st.subheader("📦 Push Sequence")

            pushes = res.get("pushes", [])
            if not pushes:
                st.write("No pushes returned.")
            else:
                for i, p in enumerate(pushes, start=1):
                    st.write(
                        f"{i:02d}. Dir={p['direction']}  | "
                        f"Box=({p['box_row']}, {p['box_col']})  | "
                        f"WalkCost={p['walk_cost']}"
                    )

                # Download text
                txt_lines = [
                    "Sokoban Push Sequence",
                    "======================",
                    f"Solved: {res.get('solved')}",
                    f"Total pushes: {res.get('total_pushes', 0)}",
                    f"Time: {res.get('time_seconds', 0.0)} s",
                    f"Expansions: {res.get('expansions', 0)}",
                    f"LLM calls: {res.get('llm_calls', 0)}",
                    "",
                    "Initial state:",
                    res.get("initial_state", ""),
                    "",
                    "Pushes:",
                ]
                for i, p in enumerate(pushes, start=1):
                    txt_lines.append(
                        f"{i:02d}. {p['direction']}  box=({p['box_row']}, {p['box_col']})  walk_cost={p['walk_cost']}"
                    )

                st.download_button(
                    "📥 Download Push Sequence",
                    data="\n".join(txt_lines),
                    file_name="sokoban_pushes.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
        else:
            st.error(f"❌ Not solved: {res.get('error', 'Unknown error')}")
            st.info(
                f"⏱️ {res.get('time_seconds', 0.0)}s | "
                f"🔍 {res.get('expansions', 0)} expansions | "
                f"🤖 {res.get('llm_calls', 0)} LLM calls"
            )


if __name__ == "__main__":
    main()
