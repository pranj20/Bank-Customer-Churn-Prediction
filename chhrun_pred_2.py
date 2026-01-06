import pandas as pd
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
from streamlit_option_menu import option_menu
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# Set page config
st.set_page_config(page_title="Bank Churn Dashboard", layout="wide")

# Sidebar menu
with st.sidebar:
    selected = option_menu(
        menu_title="Dashboard",
        options=["Home", "Prediction", "Customer Analysis", "Suggestions", "Business Impact", "About"],
        icons=["house", "graph-up", "people", "lightbulb", "briefcase", "info-circle"],
        menu_icon="cast",
        default_index=0,
    )

# Dummy model loader
def load_model():
    def dummy_model(X):
        return np.random.randint(0, 2, size=len(X))
    def dummy_proba(X):
        probs = np.random.random(size=(len(X), 2))
        probs = probs / probs.sum(axis=1, keepdims=True)
        return probs
    model = type('', (), {})()
    model.predict = dummy_model
    model.predict_proba = dummy_proba
    return model

@st.cache_data
def load_data():
    np.random.seed(42)
    size = 10000  # Changed to 10,000 customers
    return pd.DataFrame({
        'CreditScore': np.random.randint(350, 850, size),
        'Geography': np.random.choice(['France', 'Germany', 'Spain'], size),
        'Gender': np.random.choice(['Male', 'Female'], size),
        'Age': np.random.randint(18, 80, size),
        'Tenure': np.random.randint(0, 10, size),
        'Balance': np.random.uniform(0, 250000, size),
        'NumOfProducts': np.random.randint(1, 4, size),
        'HasCrCard': np.random.choice([0, 1], size),
        'IsActiveMember': np.random.choice([0, 1], size),
        'EstimatedSalary': np.random.uniform(10000, 150000, size),
        'Exited': np.random.choice([0, 1], size, p=[0.75, 0.25])
    })

# Home Page
if selected == "Home":
    st.title("Bank Customer Churn Dashboard")
    st.write("## Welcome to the Bank Churn Prediction Dashboard")

    df = load_data()  # Load data to get dynamic counts
    total_customers = len(df)
    churn_rate = df['Exited'].mean()
    retention_rate = 1 - churn_rate

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Total Customers", value=f"{total_customers:,}")
    with col2:
        st.metric(label="Churn Rate", value=f"{churn_rate:.0%}", delta="-2%")
    with col3:
        st.metric(label="Retention Rate", value=f"{retention_rate:.0%}", delta="2%")

    st.subheader("Monthly Churn Rate")
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
    churn_rates = [0.24, 0.22, 0.25, 0.23, 0.21, 0.23]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(months, churn_rates, marker='o', linewidth=2)
    ax.set_ylabel('Churn Rate')
    ax.set_title('Monthly Churn Rate')
    ax.grid(True, linestyle='--', alpha=0.7)
    st.pyplot(fig)

# Prediction Page
elif selected == "Prediction":
    st.title("Customer Churn Prediction")
    st.header("Enter Customer Information")
    col1, col2 = st.columns(2)
    with col1:
        credit_score = st.slider("Credit Score", 300, 850, 650)
        age = st.slider("Age", 18, 100, 35)
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Balance", min_value=0.0, value=5000.0)
        num_of_products = st.slider("Number of Products", 1, 4, 1)
    with col2:
        estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)
        geography = st.radio("Geography", ["France", "Germany", "Spain"])
        gender = st.radio("Gender", ["Male", "Female"])
        has_credit_card = st.checkbox("Has Credit Card")
        is_active_member = st.checkbox("Is Active Member")

    if st.button("Predict"):
        input_dict = {
            'CreditScore': credit_score,
            'Age': age,
            'Tenure': tenure,
            'Balance': balance,
            'NumOfProducts': num_of_products,
            'EstimatedSalary': estimated_salary,
            'Geography_Germany': 1 if geography == 'Germany' else 0,
            'Geography_Spain': 1 if geography == 'Spain' else 0,
            'Gender_Female': 1 if gender == 'Female' else 0,
            'HasCrCard': int(has_credit_card),
            'IsActiveMember': int(is_active_member)
        }

        column_mapping = {
            'CreditScore': 'Feature_1',
            'Age': 'Feature_2',
            'Tenure': 'Feature_3',
            'Balance': 'Feature_4',
            'NumOfProducts': 'Feature_5',
            'EstimatedSalary': 'Feature_6',
            'Geography_Germany': 'Feature_7',
            'Geography_Spain': 'Feature_8',
            'Gender_Female': 'Feature_9',
            'HasCrCard': 'Feature_10',
            'IsActiveMember': 'Feature_11'
        }

        input_data_for_model = pd.DataFrame({
            column_mapping[k]: [v] for k, v in input_dict.items()
        })

        try:
            model = load_model()
            probabilities = model.predict_proba(input_data_for_model)[0]
            prediction = model.predict(input_data_for_model)[0]

            st.subheader("Prediction Results")
            col1, col2 = st.columns(2)
            with col1:
                st.success("Customer likely to STAY" if prediction == 0 else "Customer likely to CHURN")
            with col2:
                fig, ax = plt.subplots(figsize=(4, 0.8))
                ax.barh([""], [probabilities[1]], color='#ff9999')
                ax.barh([""], [1 - probabilities[1]], left=[probabilities[1]], color='#99ff99')
                ax.text(probabilities[1] / 2, 0, f"{probabilities[1]:.1%}", ha='center', va='center', color='white')
                ax.text(probabilities[1] + (1 - probabilities[1]) / 2, 0, f"{probabilities[0]:.1%}", ha='center', va='center', color='white')
                ax.set_xlim(0, 1)
                ax.set_yticks([])
                ax.set_xticks([])
                st.pyplot(fig)

        except Exception as e:
            st.error(f"Error making prediction: {e}")

# Customer Analysis
elif selected == "Customer Analysis":
    st.title("Customer Analysis")
    df = load_data()
    analysis_type = st.selectbox("Choose analysis type", [
        "Churn Rate by Geography",
        "Feature Distribution",
        "Churn vs Retention Comparison",
        "Customer Segmentation",
        "Feature Importance"
    ])

    if analysis_type == "Churn Rate by Geography":
        geo_filter = st.multiselect("Select Geography", df['Geography'].unique(), default=list(df['Geography'].unique()))
        filtered_df = df[df['Geography'].isin(geo_filter)]
        churn_by_geo = filtered_df.groupby('Geography')['Exited'].mean().reset_index()
        fig = px.bar(churn_by_geo, x='Geography', y='Exited', color='Exited', color_continuous_scale='reds', title="Churn Rate by Geography")
        st.plotly_chart(fig)

    elif analysis_type == "Feature Distribution":
        feature = st.selectbox("Select Feature", ['CreditScore', 'Age', 'Balance', 'EstimatedSalary'])
        fig, ax = plt.subplots()
        ax.hist(df[feature], bins=30, color='skyblue', edgecolor='black')
        ax.set_title(f"Distribution of {feature}")
        st.pyplot(fig)

    elif analysis_type == "Churn vs Retention Comparison":
        churned = df[df['Exited'] == 1]
        retained = df[df['Exited'] == 0]
        feature = st.selectbox("Select Feature to Compare", ['CreditScore', 'Age', 'Balance', 'EstimatedSalary'])
        comparison_df = pd.DataFrame({
            'Status': ['Churned', 'Retained'],
            'Average': [churned[feature].mean(), retained[feature].mean()]
        })
        st.bar_chart(data=comparison_df.set_index('Status'))

    elif analysis_type == "Customer Segmentation":
        st.subheader("Customer Segmentation using K-Means")
        features = ['CreditScore', 'Age', 'Balance', 'EstimatedSalary']
        X = df[features]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        kmeans = KMeans(n_clusters=3, random_state=42)
        df['Segment'] = kmeans.fit_predict(X_scaled)

        pca = PCA(n_components=2)
        components = pca.fit_transform(X_scaled)
        df['PCA1'] = components[:, 0]
        df['PCA2'] = components[:, 1]

        fig = px.scatter(df, x='PCA1', y='PCA2', color=df['Segment'].astype(str),
                         title="Customer Clusters", hover_data=features)
        st.plotly_chart(fig)

        st.subheader("Segment Averages")
        st.dataframe(df.groupby('Segment')[features].mean().round(2))

    elif analysis_type == "Feature Importance":
        st.subheader("📊 Top Churn Drivers (Simulated)")
        feature_importance = {
            'Age': 0.25, 'Balance': 0.20, 'CreditScore': 0.15,
            'IsActiveMember': 0.14, 'EstimatedSalary': 0.10,
            'NumOfProducts': 0.08, 'Tenure': 0.05, 'Gender_Female': 0.03
        }
        importance_df = pd.DataFrame(list(feature_importance.items()), columns=["Feature", "Importance"])
        importance_df = importance_df.sort_values(by="Importance", ascending=True)  # ascending for horizontal bar chart

        fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                     title="Simulated Feature Importance", color='Importance', color_continuous_scale='blues')
        st.plotly_chart(fig)

# Business Impact
elif selected == "Business Impact":
    st.title("\U0001F4BC Business Impact Analysis")
    df = load_data()
    churn_rate = df['Exited'].mean()
    avg_balance = df['Balance'].mean()
    avg_salary = df['EstimatedSalary'].mean()

    fee_multiplier = 0.015
    revenue_loss = df[df['Exited'] == 1]['Balance'].sum() * fee_multiplier

    df['LTV'] = df['EstimatedSalary'] * df['Tenure'] * 0.1

    st.subheader("\U0001F4CA Key Business KPIs")
    col1, col2, col3 = st.columns(3)
    col1.metric("Churn Rate", f"{churn_rate*100:.2f}%")
    col2.metric("Average Salary", f"${avg_salary:,.0f}")
    col3.metric("Estimated Revenue Loss", f"${revenue_loss:,.0f}", delta="-5%")

    st.subheader("\U0001F4B0 Lifetime Value (LTV) Distribution")
    fig, ax = plt.subplots()
    ax.hist(df['LTV'], bins=30, color='green', edgecolor='black')
    ax.set_title("Customer Lifetime Value Distribution")
    ax.set_xlabel("LTV ($)")
    ax.set_ylabel("Number of Customers")
    st.pyplot(fig)

    st.subheader("\U0001F50D Top 10 Customers by LTV")
    top_customers = df.sort_values(by='LTV', ascending=False).head(10)
    st.dataframe(top_customers[['CreditScore', 'Age', 'LTV', 'Balance', 'EstimatedSalary']])

elif selected == "Suggestions":
    st.title("🧠 Personalized Retention Suggestions")

    st.markdown("#### 👉 Enter Key Customer Information")
    st.markdown("We’ll provide strategic suggestions based on selected inputs.")

    # Input Fields
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 18, 100, 35)
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Balance", min_value=0.0, step=100.0, value=5000.0)
        num_products = st.slider("Number of Products", 1, 4, 1)

    with col2:
        geography = st.radio("Geography", ("France", "Germany", "Spain"))
        gender = st.radio("Gender", ("Male", "Female"))
        has_credit_card = st.checkbox("Has Credit Card")
        is_active = st.checkbox("Is Active Member")

    if st.button("Generate Suggestions"):
        st.subheader("📋 Strategic Suggestions")

        # Suggestion logic
        if age < 30:
            st.info("🎓 Consider offering student-friendly or early-career financial packages.")
        elif age >= 30 and age <= 50:
            st.success("💼 Promote long-term savings plans, home loans, and investment advice.")
        else:
            st.warning("👴 Provide retirement planning, wealth management & stability-focused offers.")

        if tenure < 3:
            st.info("🕰️ New customer – offer loyalty bonuses to increase tenure.")
        elif tenure >= 7:
            st.success("🏅 Long-tenure customer – reward with premium services and personal attention.")

        if geography == "Germany":
            st.warning("📍 Germany has higher churn risk – focus on region-specific engagement.")
        elif geography == "Spain":
            st.info("🇪🇸 Offer cashback or loyalty perks for Spanish customers.")

        if not has_credit_card:
            st.info("💳 Offer credit card benefits or onboarding incentives.")
        else:
            st.success("✅ Encourage use of credit card-linked offers and reward points.")

        if not is_active:
            st.warning("⚠️ Low activity detected – initiate engagement via mobile/email campaigns.")
        else:
            st.success("🎯 Active customer – cross-sell more products or refer-a-friend bonuses.")

        if num_products == 1:
            st.info("🛍️ Try bundling services to encourage product adoption.")
        elif num_products >= 3:
            st.success("🌟 Valued multi-product customer – prioritize retention with personalized service.")

# About
elif selected == "About":
    st.title("About This Dashboard")
    st.write("""
    This dashboard simulates a bank customer churn prediction system.
    It provides insights and visualizations to help understand churn drivers,
    predict customer churn, segment customers, and estimate business impact.
    
    Developed by [Your Name].
    """)

