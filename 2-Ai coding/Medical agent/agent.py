
import streamlit as st
from groq import Groq
import pandas as pd
import os
import uuid
import re

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="MED-445 Medical Bot",
    page_icon="🏥",
    layout="wide"
)

st.title("Medical Bot")


# =====================================================
# 2. CSV CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "appointments.csv")

REQUIRED_COLUMNS = [
    "booking_id",
    "appointment_date",
    "day_of_week",
    "slot_start_time",
    "slot_end_time",
    "doctor_id",
    "doctor_name",
    "specialty",
    "patient_id",
    "patient_name",
    "patient_age",
    "patient_contact",
    "appointment_reason",
    "booking_status",
    "duration_minutes",
    "test_data"
]


def load_data():

    df = pd.read_csv(
        CSV_FILE,
        dtype=str,
        keep_default_na=False
    )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    return df


def save_data(df):

    temp_file = CSV_FILE + ".tmp"

    df.to_csv(
        temp_file,
        index=False,
        encoding="utf-8"
    )

    os.replace(temp_file, CSV_FILE)


try:

    data = load_data()

except Exception as e:

    st.error(f"CSV Error: {e}")
    st.stop()


# =====================================================
# 3. SIDEBAR
# =====================================================

key = st.sidebar.text_input(
    "Enter your groq key",
    type="password"
)

st.sidebar.caption("MED-445 Hospital Assistant")

if st.sidebar.button("Refresh Appointment Data"):
    st.rerun()


# =====================================================
# 4. APPOINTMENT DATA
# =====================================================

st.subheader("Appointments Data")

st.dataframe(
    data,
    hide_index=True,
    use_container_width=True
)


# =====================================================
# 5. SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "booking" not in st.session_state:
    st.session_state.booking = None

if "booking_step" not in st.session_state:
    st.session_state.booking_step = None


# =====================================================
# 6. HELPER FUNCTIONS
# =====================================================

def normalize(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def get_available_slots():

    df = load_data()

    return df[
        df["booking_status"].str.lower() == "available"
    ]


def get_doctors():

    slots = get_available_slots()

    return sorted(
        slots["doctor_name"].unique().tolist()
    )


def bot_message(message):

    st.session_state.messages.append({
        "role": "assistant",
        "content": message
    })


def reset_booking():

    st.session_state.booking = None
    st.session_state.booking_step = None


# =====================================================
# 7. START BOOKING
# =====================================================

def start_booking():

    doctors = get_doctors()

    if not doctors:

        bot_message(
            "Sorry, there are currently no available doctors."
        )
        return

    st.session_state.booking = {}

    st.session_state.booking_step = "doctor"

    bot_message(
        "Welcome! I can help you book an appointment.\n\n"
        "Available doctors:\n"
        + "\n".join("- " + doctor for doctor in doctors)
        + "\n\nWhich doctor would you like to consult?"
    )


# =====================================================
# 8. BOOKING CONVERSATION
# =====================================================

def process_booking(user_input):

    step = st.session_state.booking_step

    booking = st.session_state.booking

    if user_input.lower().strip() in ["cancel", "stop", "exit"]:

        reset_booking()

        bot_message(
            "Your booking process has been cancelled."
        )
        return

    # ---------------------------------------------
    # SELECT DOCTOR
    # ---------------------------------------------

    if step == "doctor":

        doctors = get_doctors()

        selected = None

        for doctor in doctors:

            if normalize(doctor) in normalize(user_input):

                selected = doctor
                break

        if not selected:

            bot_message(
                "Doctor not found or no slots available.\n"
                "Please select one of these doctors:\n"
                + "\n".join("- " + d for d in doctors)
            )
            return

        booking["doctor"] = selected

        slots = get_available_slots()

        doctor_slots = slots[
            slots["doctor_name"] == selected
        ]

        dates = sorted(
            doctor_slots["appointment_date"].unique().tolist()
        )

        st.session_state.booking_step = "date"

        bot_message(
            f"You selected {selected}.\n\n"
            "Available dates:\n"
            + "\n".join("- " + d for d in dates)
            + "\n\nPlease enter your preferred date in YYYY-MM-DD format."
        )

    # ---------------------------------------------
    # SELECT DATE
    # ---------------------------------------------

    elif step == "date":

        slots = get_available_slots()

        doctor_slots = slots[
            slots["doctor_name"] == booking["doctor"]
        ]

        selected_date = user_input.strip()

        matching = doctor_slots[
            doctor_slots["appointment_date"] == selected_date
        ]

        if matching.empty:

            bot_message(
                "That date is not available for this doctor.\n"
                "Please choose one of these dates:\n"
                + "\n".join(
                    "- " + d
                    for d in sorted(
                        doctor_slots["appointment_date"].unique()
                    )
                )
            )
            return

        booking["date"] = selected_date

        times = sorted(
            matching["slot_start_time"].unique().tolist()
        )

        st.session_state.booking_step = "time"

        bot_message(
            "Available time slots:\n"
            + "\n".join("- " + t for t in times)
            + "\n\nEnter your preferred time in HH:MM format."
        )

    # ---------------------------------------------
    # SELECT TIME
    # ---------------------------------------------

    elif step == "time":

        slots = get_available_slots()

        matching = slots[
            (slots["doctor_name"] == booking["doctor"])
            &
            (slots["appointment_date"] == booking["date"])
            &
            (slots["slot_start_time"] == user_input.strip())
        ]

        if matching.empty:

            available_times = slots[
                (slots["doctor_name"] == booking["doctor"])
                &
                (slots["appointment_date"] == booking["date"])
            ]["slot_start_time"].tolist()

            bot_message(
                "That time is unavailable.\n"
                "Available times:\n"
                + "\n".join("- " + t for t in available_times)
            )
            return

        booking["time"] = user_input.strip()

        st.session_state.booking_step = "name"

        bot_message(
            "Great! The selected slot is available.\n\n"
            "Please enter the patient's full name."
        )

    # ---------------------------------------------
    # PATIENT NAME
    # ---------------------------------------------

    elif step == "name":

        if len(user_input.strip()) < 2:

            bot_message("Please enter a valid patient name.")
            return

        booking["patient_name"] = user_input.strip()

        st.session_state.booking_step = "age"

        bot_message("Please enter the patient's age.")

    # ---------------------------------------------
    # PATIENT AGE
    # ---------------------------------------------

    elif step == "age":

        if not user_input.strip().isdigit():

            bot_message("Please enter age as a number.")
            return

        age = int(user_input.strip())

        if age < 1 or age > 120:

            bot_message("Please enter an age between 1 and 120.")
            return

        booking["patient_age"] = str(age)

        st.session_state.booking_step = "contact"

        bot_message(
            "Please enter a 10-digit contact number."
        )

    # ---------------------------------------------
    # PATIENT CONTACT
    # ---------------------------------------------

    elif step == "contact":

        contact = user_input.strip()

        if not contact.isdigit() or len(contact) != 10:

            bot_message(
                "Invalid contact number. "
                "Please enter a valid 10-digit number."
            )
            return

        booking["patient_contact"] = contact

        st.session_state.booking_step = "reason"

        bot_message(
            "Please enter the reason for your appointment."
        )

    # ---------------------------------------------
    # APPOINTMENT REASON
    # ---------------------------------------------

    elif step == "reason":

        if not user_input.strip():

            bot_message("Please enter an appointment reason.")
            return

        booking["reason"] = user_input.strip()

        st.session_state.booking_step = "confirm"

        bot_message(
            "Please verify your appointment details:\n\n"
            f"Doctor: {booking['doctor']}\n"
            f"Date: {booking['date']}\n"
            f"Time: {booking['time']}\n"
            f"Patient: {booking['patient_name']}\n"
            f"Age: {booking['patient_age']}\n"
            f"Contact: {booking['patient_contact']}\n"
            f"Reason: {booking['reason']}\n\n"
            "Type YES to confirm or NO to cancel."
        )

    # ---------------------------------------------
    # CONFIRM APPOINTMENT
    # ---------------------------------------------

    elif step == "confirm":

        answer = user_input.strip().lower()

        if answer in ["no", "n", "cancel"]:

            reset_booking()

            bot_message(
                "Your appointment booking was cancelled. "
                "No changes were made to the CSV."
            )
            return

        if answer not in ["yes", "y"]:

            bot_message(
                "Please type YES to confirm or NO to cancel."
            )
            return

        # Reload CSV and verify availability again

        latest_data = load_data()

        matching = latest_data[
            (latest_data["doctor_name"] == booking["doctor"])
            &
            (latest_data["appointment_date"] == booking["date"])
            &
            (latest_data["slot_start_time"] == booking["time"])
            &
            (latest_data["booking_status"].str.lower() == "available")
        ]

        if matching.empty:

            reset_booking()

            bot_message(
                "Sorry! This slot was booked by someone else. "
                "Please start a new booking."
            )
            return

        idx = matching.index[0]

        booking_id = (
            "MED445-" + uuid.uuid4().hex[:8].upper()
        )

        patient_id = (
            "P-" + uuid.uuid4().hex[:8].upper()
        )

        latest_data.loc[idx, "booking_id"] = booking_id

        latest_data.loc[idx, "patient_id"] = patient_id

        latest_data.loc[idx, "patient_name"] = booking["patient_name"]

        latest_data.loc[idx, "patient_age"] = booking["patient_age"]

        latest_data.loc[idx, "patient_contact"] = booking["patient_contact"]

        latest_data.loc[idx, "appointment_reason"] = booking["reason"]

        latest_data.loc[idx, "booking_status"] = "Booked"

        try:

            save_data(latest_data)

            reset_booking()

            bot_message(
                "APPOINTMENT BOOKED SUCCESSFULLY!\n\n"
                f"Booking ID: {booking_id}\n"
                f"Patient ID: {patient_id}\n"
                f"Doctor: {booking['doctor']}\n"
                f"Date: {booking['date']}\n"
                f"Time: {booking['time']}\n"
                f"Patient: {booking['patient_name']}\n\n"
                "Your appointment has been saved successfully."
            )

        except Exception as e:

            bot_message(
                f"Unable to save appointment: {e}"
            )


# =====================================================
# 9. GENERAL APPOINTMENT QUESTIONS USING GROQ
# =====================================================

def ask_groq(question):

    if not key:

        bot_message(
            "Please enter your Groq API key in the sidebar."
        )
        return

    try:

        client = Groq(api_key=key)

        latest_data = load_data()

        useful_columns = [
            "booking_id",
            "appointment_date",
            "day_of_week",
            "slot_start_time",
            "slot_end_time",
            "doctor_id",
            "doctor_name",
            "specialty",
            "booking_status"
        ]

        appointment_data = latest_data[useful_columns].copy()

        # Filter by doctor name

        for doctor in appointment_data["doctor_name"].unique():

            if normalize(doctor) in normalize(question):

                appointment_data = appointment_data[
                    appointment_data["doctor_name"] == doctor
                ]
                break

        # Filter by exact date

        for date in appointment_data["appointment_date"].unique():

            if date and date in question:

                appointment_data = appointment_data[
                    appointment_data["appointment_date"] == date
                ]
                break

        # Filter by availability

        if any(word in question.lower() for word in [
            "available", "availability", "free slots", "open slots"
        ]):

            appointment_data = appointment_data[
                appointment_data["booking_status"].str.lower()
                == "available"
            ]

        # Limit records to keep API requests small

        appointment_data = appointment_data.head(30)

        context = appointment_data.to_string(index=False)

        rule = """
        You are a hospital appointment assistant.

        Only answer questions about hospital appointments,
        doctors, availability and schedules.

        Use only the appointment data provided.

        Never invent appointment information.

        Never claim to book or cancel appointments through AI.

        For actual booking, direct users to say:
        'I want to book an appointment.'

        Never diagnose medical conditions or prescribe medicines.
        For medical concerns, recommend consulting a qualified doctor.

        For unrelated questions, respond:
        'I am medical bot MED-445 only help with hospital questions.'
        """

        response = client.chat.completions.create(

            model="openai/gpt-oss-20b",

            messages=[
                {
                    "role": "system",
                    "content": rule
                },
                {
                    "role": "user",
                    "content": (
                        "Appointment records:\n"
                        + context
                        + "\n\nQuestion: "
                        + question
                    )
                }
            ],

            temperature=0.2,
            max_tokens=700
        )

        bot_message(
            response.choices[0].message.content
        )

    except Exception as e:

        bot_message(
            f"Unable to get AI response: {e}"
        )


# =====================================================
# 10. CHAT INTERFACE
# =====================================================

st.markdown("---")

st.subheader("🤖 Chat with MED-445")

# Process user input

q = st.chat_input(
    placeholder="Ask about appointments or type 'Book appointment'..."
)

if q:

    st.session_state.messages.append({
        "role": "user",
        "content": q
    })

    if st.session_state.booking_step:

        process_booking(q)

    elif any(word in q.lower() for word in [
        "book appointment",
        "book an appointment",
        "make an appointment",
        "schedule appointment",
        "schedule an appointment"
    ]):

        start_booking()

    else:

        ask_groq(q)


# Display chat history

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =====================================================
# 11. FOOTER
# =====================================================

st.caption(
    "MED-445 BOT is a medical bot that helps "
    "with hospital appointments and related queries."
)

st.caption(
    "Synthetic test data only. "
    "Not intended for real patient records."
)
