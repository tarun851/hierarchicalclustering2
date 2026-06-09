import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

import scipy.cluster.hierarchy as sch

import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff


# =====================================================
# CONFIG
# =====================================================

st.set_page_config(
    page_title="Hierarchical Clustering",
    page_icon="🌳",
    layout="wide"
)

MODEL_DIR = "models"

os.makedirs(
    MODEL_DIR,
    exist_ok=True)


# =====================================================
# SAVE
# =====================================================

def save_model(
    scaler,
    features,
    centers
):

    joblib.dump(
        scaler,
        f"{MODEL_DIR}/scaler.pkl"
    )

    joblib.dump(
        features,
        f"{MODEL_DIR}/features.pkl"
    )

    joblib.dump(
        centers,
        f"{MODEL_DIR}/centers.pkl"
    )


# =====================================================
# LOAD
# =====================================================

def load_model():

    try:

        return (

            joblib.load(
                f"{MODEL_DIR}/scaler.pkl"
            ),

            joblib.load(
                f"{MODEL_DIR}/features.pkl"
            ),

            joblib.load(
                f"{MODEL_DIR}/centers.pkl"
            )

        )

    except:

        return None


# =====================================================
# SESSION
# =====================================================

defaults = {

    "scaler": None,
    "features": [],
    "cluster_df": None,
    "centers": None,
    "dendrogram": None

}

for k, v in defaults.items():

    if k not in st.session_state:

        st.session_state[k] = v


loaded = load_model()

if loaded:

    (
        st.session_state.scaler,
        st.session_state.features,
        st.session_state.centers
    ) = loaded


# =====================================================
# HEADER
# =====================================================

st.title(
    "🌳 Hierarchical Clustering + Prediction"
)


# =====================================================
# FILE
# =====================================================

file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)


# =====================================================
# MAIN
# =====================================================

if file:

    df = pd.read_csv(
        file
    )

    tabs = st.tabs(

        [

            "Dataset",

            "Training",

            "Prediction"

        ]

    )


    # =================================================
    # DATASET
    # =================================================

    with tabs[0]:

        st.dataframe(
            df.head()
        )

        st.write(
            df.shape
        )


    # =================================================
    # TRAIN
    # =================================================

    with tabs[1]:

        numeric = (

            df

            .select_dtypes(
                include=np.number
            )

            .columns

            .tolist()

        )

        features = st.multiselect(

            "Features",

            numeric,

            default=numeric[:2]

        )

        if len(
            features
        ) >= 2:

            X = df[
                features
            ]

            scaler = StandardScaler()

            X_scaled = (

                scaler

                .fit_transform(
                    X
                )

            )

            # ===================================
            # DENDROGRAM
            # ===================================

            if st.button(
                "Generate Dendrogram"
            ):

                fig = ff.create_dendrogram(

                    X_scaled,

                    linkagefun=lambda x:

                    sch.linkage(
                        x,
                        method="ward"
                    )

                )

                st.session_state.dendrogram = fig


            if (

                st.session_state
                .dendrogram
                is not None

            ):

                st.plotly_chart(

                    st.session_state
                    .dendrogram,

                    use_container_width=True

                )


            # ===================================
            # TRAIN
            # ===================================

            n = st.slider(
                "Clusters",
                2,
                10,
                3
            )

            if st.button(
                "Train"
            ):

                model = (

                    AgglomerativeClustering(

                        n_clusters=n

                    )

                )

                labels = (

                    model

                    .fit_predict(
                        X_scaled
                    )

                )

                result = df.copy()

                result[
                    "Cluster"
                ] = labels

                centers = (

                    result

                    .groupby(
                        "Cluster"
                    )[features]

                    .mean()

                    .values

                )

                st.session_state.scaler = scaler
                st.session_state.features = features
                st.session_state.centers = centers
                st.session_state.cluster_df = result

                save_model(

                    scaler,

                    features,

                    centers

                )

            if (

                st.session_state
                .cluster_df

                is not None

            ):

                result = (

                    st.session_state
                    .cluster_df

                )

                st.dataframe(
                    result
                )

                fig = px.scatter(

                    result,

                    x=features[0],

                    y=features[1],

                    color=result[
                        "Cluster"
                    ].astype(
                        str
                    )

                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                fig2 = px.histogram(

                    result,

                    x="Cluster"

                )

                st.plotly_chart(
                    fig2,
                    use_container_width=True
                )


    # =================================================
    # PREDICT
    # =================================================

    with tabs[2]:

        if (

            st.session_state.centers
            is None

        ):

            st.info(
                "Train model first"
            )

        else:

            vals = []

            cols = st.columns(

                len(

                    st.session_state
                    .features

                )

            )

            for i, f in enumerate(

                st.session_state
                .features

            ):

                vals.append(

                    cols[
                        i
                    ].number_input(
                        f,
                        value=0.0
                    )

                )

            if st.button(
                "Predict Cluster"
            ):

                row = pd.DataFrame(

                    [vals],

                    columns=

                    st.session_state
                    .features

                )

                scaled = (

                    st.session_state
                    .scaler
                    .transform(
                        row
                    )

                )

                centers_scaled = (

                    st.session_state
                    .scaler
                    .transform(

                        pd.DataFrame(

                            st.session_state
                            .centers,

                            columns=
                            st.session_state
                            .features

                        )

                    )

                )

                dist = np.linalg.norm(

                    centers_scaled

                    -

                    scaled,

                    axis=1

                )

                pred = np.argmin(
                    dist
                )

                st.success(
                    f"Predicted Cluster → {pred}"
                )

                fig = go.Figure()

                fig.add_trace(

                    go.Bar(

                        x=[

                            f"C{i}"

                            for i in range(
                                len(dist)
                            )

                        ],

                        y=dist

                    )

                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

else:

    st.info(
        "Upload CSV"
    )