"""
Streamlit UI for Sokoban Solver with Animation Playback
"""

import os
import time as time_module
import requests
import streamlit as st

st.set_page_config(
    page_title="Sokoban Solver",
    page_icon="📦",
    layout="wide",
)

API_URL = os.getenv("API_URL", "http://localhost:8000")
TILE = 65  # Increased for larger display


def render_state_html(state_text: str, tile_px: int = TILE) -> str:
    """Render ASCII state as HTML grid"""
    if not state_text:
        return ""
    
    lines = state_text.strip().split("\n")
    h = len(lines)
    w = max(len(line) for line in lines) if lines else 0

    html = (
        '<div style="display:inline-block;padding:14px;border-radius:16px;'
        'background:rgba(0,0,0,0.22);border:1px solid rgba(255,255,255,0.1);">'
        f'<div style="display:grid;grid-template-columns:repeat({w},{tile_px}px);'
        'gap:2px;background:rgba(0,0,0,0.28);padding:10px;border-radius:12px;">'
    )

    for line in lines:
        line = line.ljust(w)
        for ch in line:
            if ch == "#":
                html += f'<div style="width:{tile_px}px;height:{tile_px}px;background:#6b5345;border:2px solid #5d4737;"></div>'
            else:
                if ch in (".", "+", "*"):
                    base = "background:#ffcccb;border:2px solid #ff4444;"
                else:
                    base = "background:#f5deb3;border:1px solid #cd853f;"
                inner = ""
                if ch == ".":
                    inner = '<div style="font-size:20px;opacity:0.6;">•</div>'
                elif ch == "@":
                    inner = '<div style="font-size:30px;">🧍</div>'
                elif ch == "+":
                    inner = '<div style="font-size:30px;">🧍</div>'
                elif ch == "$":
                    inner = '<div style="font-size:28px;">📦</div>'
                elif ch == "*":
                    inner = '<div style="font-size:28px;">✅</div>'

                html += f'<div style="width:{tile_px}px;height:{tile_px}px;display:flex;align-items:center;justify-content:center;{base}">{inner}</div>'

    html += "</div></div>"
    return html


def main():
    # Session state initialization
    if "level_input" not in st.session_state:
        st.session_state.level_input = ""
    if "solve_result" not in st.session_state:
        st.session_state.solve_result = None
    if "states" not in st.session_state:
        st.session_state.states = None
    if "descriptions" not in st.session_state:
        st.session_state.descriptions = None
    if "cur_step" not in st.session_state:
        st.session_state.cur_step = 0
    if "playing" not in st.session_state:
        st.session_state.playing = False
    if "animation_speed" not in st.session_state:
        st.session_state.animation_speed = 0.3  # Default 300ms
    if "last_step_time" not in st.session_state:
        st.session_state.last_step_time = 0

    # Header
    st.markdown(
        """
        <div style='background:rgba(255,255,255,0.06);
                    border-radius:16px;
                    padding:16px 18px;
                    border:1px solid rgba(255,255,255,0.10)'>
            <div style='font-weight:700;font-size:22px'>
                🎮 Sokoban AI Solver
            </div>
            <div style='opacity:0.7'>
                Interactive animation with step-by-step playback
            </div>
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
            "2. Choose solver strategy\n"
            "3. Click **Solve with AI**\n"
            "4. Use playback controls:\n"
            "   - ▶️ Play: Auto-play animation\n"
            "   - ⏸️ Pause: Stop animation\n"
            "   - ⏭️ Next: Step forward\n"
            "   - ⏮️ Previous: Step backward"
        )

        st.divider()
        st.subheader("📝 Examples")

        if st.button("🟢 Microban #1"):
            st.session_state.level_input = """####
#. #
#  ###
#*@  #
#  $ #
#  ###
####"""

        if st.button("🟡 Microban #5"):
            st.session_state.level_input = """#####
#   #
# $ #
# $$#
#. .###
#@+   #
#######"""

    col1, col2 = st.columns([1, 1])

    # Left: input + controls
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
            help="plateau-llm: adaptive LLM usage; llm-wa: LLM from the start",
        )

        if not online:
            st.error("⚠️ API offline. Start the server then refresh.")
        elif st.button("🧠 Solve with AI", type="primary", use_container_width=True):
            with st.spinner("Solving..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/solve",
                        json={
                            "level": level_txt,
                            "max_time": 2000,
                            "solver_type": solver_type,
                        },
                        timeout=2100,
                    )
                except Exception as e:
                    st.error(f"Connection error: {e}")
                    return

                if resp.status_code != 200:
                    st.error(f"API error: {resp.status_code} - {resp.text}")
                    return

                result = resp.json()
                st.session_state.solve_result = result

                if result.get("solved") and result.get("detailed_moves"):
                    moves = result["detailed_moves"]
                    
                    # Extract state sequence from solver
                    state_sequence = [result["initial_state"]] + [m["state_ascii"] for m in moves]
                    descriptions = ["Initial state"] + [m["description"] for m in moves]
                    
                    st.session_state.states = state_sequence
                    st.session_state.descriptions = descriptions
                    st.session_state.moves = moves
                    st.session_state.cur_step = 0
                    st.session_state.playing = False
                    
                    pushes = [m for m in moves if m["move_type"] == "push"]
                    st.session_state.num_pushes = len(pushes)
                    st.session_state.total_moves = len(moves)
                    
                    st.success(f"✓ Solved! {len(pushes)} pushes, {len(moves)} total moves")
                    st.rerun()
                else:
                    st.session_state.states = None
                    st.session_state.descriptions = None

    # Right: results and animation
    with col2:
        st.subheader("📊 Result")

        res = st.session_state.get("solve_result")
        if not res:
            st.info("👈 Enter a puzzle and click **Solve with AI**.")
            return

        if res.get("solved"):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("✅ Status", "SOLVED")
            with c2:
                st.metric("📦 Pushes", st.session_state.get("num_pushes", 0))
            with c3:
                st.metric("👣 Moves", st.session_state.get("total_moves", 0))
            with c4:
                solver_label = {
                    "plateau-llm": "🎯 Plateau",
                    "llm-wa": "🧠 Always-LLM"
                }.get(res.get("solver_type", "plateau-llm"), "Unknown")
                st.metric("🔧 Solver", solver_label)

            st.success(
                f"⏱️ {res.get('time_seconds')}s | "
                f"🔍 {res.get('expansions')} states | "
                f"🤖 {res.get('llm_calls')} LLM calls"
            )

            st.divider()

            # Animation controls
            if st.session_state.states and len(st.session_state.states) > 0:
                st.subheader("🎬 Animation Playback")
                
                # Speed control
                col_speed1, col_speed2 = st.columns([1, 3])
                with col_speed1:
                    st.write("⚡ Speed:")
                with col_speed2:
                    speed_option = st.select_slider(
                        "Animation Speed",
                        options=["0.1x", "0.25x", "0.5x", "1x", "2x", "4x"],
                        value="1x",
                        label_visibility="collapsed"
                    )
                    # Map speed to delay (in seconds)
                    speed_map = {
                        "0.1x": 3.0,    # Very slow
                        "0.25x": 1.2,   # Slow
                        "0.5x": 0.6,    # Medium slow
                        "1x": 0.3,      # Normal
                        "2x": 0.15,     # Fast
                        "4x": 0.075     # Very fast
                    }
                    st.session_state.animation_speed = speed_map[speed_option]
                
                # Playback controls
                col_a, col_b, col_c, col_d, col_e, col_f = st.columns([1, 1, 1, 1, 1, 1])
                
                with col_a:
                    if st.button("⏮️ Prev", use_container_width=True):
                        st.session_state.playing = False
                        if st.session_state.cur_step > 0:
                            st.session_state.cur_step -= 1
                            st.rerun()
                
                with col_b:
                    if st.button("▶️ Play", use_container_width=True):
                        st.session_state.playing = True
                        st.session_state.last_step_time = time_module.time()
                        st.rerun()
                
                with col_c:
                    if st.button("⏸️ Pause", use_container_width=True):
                        st.session_state.playing = False
                        st.rerun()
                
                with col_d:
                    if st.button("⏭️ Next", use_container_width=True):
                        st.session_state.playing = False
                        if st.session_state.cur_step < len(st.session_state.states) - 1:
                            st.session_state.cur_step += 1
                            st.rerun()
                
                with col_e:
                    if st.button("🔄 Restart", use_container_width=True):
                        st.session_state.playing = False
                        st.session_state.cur_step = 0
                        st.rerun()
                
                with col_f:
                    st.write(f"**{st.session_state.cur_step + 1}/{len(st.session_state.states)}**")
                
                st.divider()
                
                # Display current state BEFORE auto-play logic
                current_desc = st.session_state.descriptions[st.session_state.cur_step]
                st.write(f"**{current_desc}**")
                
                current_state = st.session_state.states[st.session_state.cur_step]
                state_placeholder = st.empty()
                state_placeholder.markdown(render_state_html(current_state), unsafe_allow_html=True)
                
                # Progress slider
                new_step = st.slider(
                    "Manual Step Control",
                    min_value=0,
                    max_value=len(st.session_state.states) - 1,
                    value=st.session_state.cur_step,
                    key="step_slider",
                )
                
                # Handle slider change
                if new_step != st.session_state.cur_step:
                    st.session_state.cur_step = new_step
                    st.session_state.playing = False
                    st.rerun()
                
                # Auto-play logic at the end
                if st.session_state.playing:
                    current_time = time_module.time()
                    time_since_last_step = current_time - st.session_state.last_step_time
                    
                    if st.session_state.cur_step < len(st.session_state.states) - 1:
                        if time_since_last_step >= st.session_state.animation_speed:
                            st.session_state.cur_step += 1
                            st.session_state.last_step_time = current_time
                        # Keep rerunning to maintain animation
                        time_module.sleep(0.05)
                        st.rerun()
                    else:
                        # Reached the end
                        st.session_state.playing = False

        else:
            st.error(f"❌ Not solved: {res.get('error', 'Unknown error')}")
            st.info(
                f"⏱️ {res.get('time_seconds', 0.0)}s | "
                f"🔍 {res.get('expansions', 0)} expansions | "
                f"🤖 {res.get('llm_calls', 0)} LLM calls"
            )


if __name__ == "__main__":
    main()
