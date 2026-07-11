import streamlit as st
import streamlit_shadcn_ui as ui
import pandas as pd
import fetch
import hash_multiplier


def get_model_prediction_crashCNN():

    with st.spinner():
        try:
            import train
            hash_multiplier.main()
            prediction = train.predict_next_event()
            st.title(prediction)
        except Exception as e:
            st.error(f"Crash CNN prediction failed: {e}")


def get_model_prediction_crashRNN():

    with st.spinner():
        try:
            import train_rnn
            prediction = train_rnn.predict_rnn()
            st.title(prediction)
        except Exception as e:
            st.error(f"Crash RNN prediction failed: {e}")
        

def load_game_data():

    with st.spinner():
        try:
            x, source = fetch.main(return_source=True)
        except Exception as e:
            st.error(f"Failed to load game data: {e}")
            return

        payout = x.get("payout", " ")
        target = x.get("ticket", " ")
        startedAt = x.get("startedAt", " ")
        numberOfBets = x.get("numberOfBets", " ")
        serverSeed = x.get("serverSeed", " ")
        game_id = x.get("id", " ")
        endTime = x.get("endTime", " ")

        st.caption(f"Data source: {source}")

        cols = st.columns(3)
        with cols[0]:
            ui.metric_card(title="Total Payout", content=f"{payout}", description="Payout of last game", key="card1")
        with cols[1]:
            ui.metric_card(title="Game Multiplier", content=target/100, description="Crash multiplier of last Game", key="card2")
        with cols[2]:
            ui.metric_card(title="No. of Bets", content= numberOfBets, description="Bettig data of last game", key="card3")

        ui.badges(badge_list=[("game-hash", "outline"),(f"{serverSeed}", "default")], class_name="flex gap-2", key="badges1")
        


st.sidebar.title("Select Model")
selected_model = st.sidebar.selectbox("Choose a model", ["Crash CNN", "Crash RNN"])


st.title("Crash Predictor")
# st.subheader(f"Selected Model: {selected_model}")
ui.badges(badge_list=[(f"{selected_model}", "destructive")])

if st.button("Predict Next Event", key="clk_btn"):

    st.subheader("Last Game Data")
    load_game_data()

    st.subheader("Predicted Multiplier of Next Game")
    if selected_model == "Crash CNN":
        get_model_prediction_crashCNN()
    if selected_model == "Crash RNN":
        get_model_prediction_crashRNN()

    
else:
    st.subheader("Last Game Data")
    st.info("Click **Predict Next Event** to fetch the latest game data and run the prediction.")

    st.subheader("Predicted Multiplier of Next Game")
    st.info("Click **Predict Next Event** to generate a prediction.")


    
    



        












