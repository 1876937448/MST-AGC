import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression, RFE
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')
from matplotlib import font_manager

font_path = "C:/Windows/Fonts/times.ttf"

font_prop = font_manager.FontProperties(fname=font_path)

plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams['font.size'] = 16

FEATURE_CATEGORIES = {
    "annual_climate": ['Tem_Avg', 'Tem_Std', 'Tem_Max', 'Tem_Min', 'Rain_Total', 'Rain_Std', 'Sun_Total', 'Sun_Std'],
    "annual_agri_inputs": ['Agr_fer_per', 'Nit_fer_per', 'Pho_fer_per',
                           'Por_fer_per', 'Com_fer_per', 'Pesticde_per'],
    "annual_ndvi": ['NDVI_Total', 'NDVI_Mean', 'NDVI_Max', 'NDVI_Min', 'NDVI_Var'],
    "annual_seasonal": ['GDD_4_5', 'GDD_6_7', 'GDD_8_9', 'EffectiveRain_4_5',
                        'NoRain_Days_6_7', 'Sun_4_5', 'Sun_6_7', 'Sun_8_9',
                        'Peak_NDVI_7_8', 'NDVI_Integral_4_9', 'Slope_5_6', 'Slope_8_9'],

    "annual_enhanced": ['Dry_Days_4_9', 'Max_Tem_A_4_9', 'Hot_Days_30C_4_9', 'Heavy_Rain_4_9',
                        'Max_Con_Dry_4_9', 'Rainy_Days_4_9',
                        'Sun_Total_4_9', 'Avg_Tem_4_9', 'Total_Rain_4_9']
}

TARGET = 'Maize_yield'

STATIC_FEATURES_TO_EXCLUDE = ['rdls', 'Rdls']

IDENTIFIER_FEATURES = ['Year', 'CO_ID', 'County']


class AnnualFeatureAnalyzer:
    def __init__(self, data_dir="E:/pythonproject/MST-AGC/data/raw",
                 results_dir="E:/pythonproject/MST-AGC/data/processed/annual_feature_selection"):
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.data = {}
        self.combined_data = None
        self.analysis_features = None

        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

    def _convert_numeric_columns(self, df):

        for col in df.columns:
            if col in ['Year', 'CO_ID', 'County']:
                continue

            if not pd.api.types.is_numeric_dtype(df[col]):
                try:

                    df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors='coerce')
                except:
                    pass

        return df

    def load_data(self):

        print("Starting to load data...")

        yearly_path = os.path.join(self.data_dir, "yearly_features_enhanced.csv")
        self.data['yearly'] = pd.read_csv(yearly_path)
        print(f"Enhanced yearly feature data loaded, shape: {self.data['yearly'].shape}")

        self.data['yearly'] = self._convert_numeric_columns(self.data['yearly'])

        yield_path = os.path.join(self.data_dir, "yeild_1.csv")
        self.data['yield'] = pd.read_csv(yield_path)

        if pd.api.types.is_string_dtype(self.data['yield']['Maize_yield']):
            self.data['yield']['Maize_yield'] = self.data['yield']['Maize_yield'].str.strip().astype(float)
        elif not pd.api.types.is_numeric_dtype(self.data['yield']['Maize_yield']):
            self.data['yield']['Maize_yield'] = pd.to_numeric(self.data['yield']['Maize_yield'], errors='coerce')
        print(f"Target variable data loaded, shape: {self.data['yield'].shape}")

        rdls_path = os.path.join(self.data_dir, "rdls.csv")
        self.data['rdls'] = pd.read_csv(rdls_path)
        print(f"Static feature data loaded, shape: {self.data['rdls'].shape}")

        self.data['rdls'] = self._convert_numeric_columns(self.data['rdls'])

    def preprocess_data(self):

        print("Starting data preprocessing...")

        combined = pd.merge(self.data['yearly'], self.data['yield'], on=['Year', 'CO_ID'], how='inner')

        combined = pd.merge(combined, self.data['rdls'], on=['CO_ID'], how='left')

        if 'County' in self.data['yearly'].columns:
            county_map = self.data['yearly'][['CO_ID', 'County']].drop_duplicates().set_index('CO_ID')[
                'County'].to_dict()
            combined['County'] = combined['CO_ID'].map(county_map)

        print(f"Merged data shape: {combined.shape}")

        numeric_columns = combined.select_dtypes(include=[np.number]).columns.tolist()
        print(f"Number of numeric columns: {len(numeric_columns)}")

        combined = combined.drop_duplicates(subset=['Year', 'CO_ID'])

        missing_values = combined.isnull().sum()
        if missing_values.sum() > 0:
            print(f"Missing values:\n{missing_values[missing_values > 0]}")

            numeric_cols_only = combined.select_dtypes(include=[np.number]).columns
            combined[numeric_cols_only] = combined[numeric_cols_only].fillna(combined[numeric_cols_only].mean())

        self.combined_data = combined

        #
        self.analysis_features = [col for col in numeric_columns if
                                  col not in STATIC_FEATURES_TO_EXCLUDE + IDENTIFIER_FEATURES + [TARGET]]
        print(
            f"Number of features for analysis after excluding static and identifier features: {len(self.analysis_features)}")

        excluded_features = [col for col in numeric_columns if col in STATIC_FEATURES_TO_EXCLUDE + IDENTIFIER_FEATURES]
        if excluded_features:
            print(f"Excluded features: {', '.join(excluded_features)}")

        print("Data preprocessing completed")

    def correlation_analysis(self, save_figures=True):

        if self.combined_data is None or self.analysis_features is None:
            print("Please load and preprocess the data first.")
            return

        print("Starting correlation analysis...")

        if TARGET not in self.combined_data.columns:
            print(f"Target variable {TARGET} does not exist in the data.")
            return

        correlations = self.combined_data[self.analysis_features + [TARGET]].corr()[TARGET].sort_values(ascending=False)

        #
        correlations.to_csv(os.path.join(self.results_dir, 'target_correlations.csv'))
        print(f"Feature-target correlations saved to {os.path.join(self.results_dir, 'target_correlations.csv')}")

        plt.figure(figsize=(16, 14))
        top_corr = correlations.iloc[1:21]
        sns.barplot(x=top_corr.values, y=top_corr.index)
        plt.title(f'Top 20 Features with Highest Correlation to {TARGET}', fontsize=18)
        plt.xlabel('Pearson Correlation Coefficient', fontsize=14)
        plt.yticks(fontsize=12)
        plt.xticks(fontsize=12)
        plt.tight_layout()

        if save_figures:
            plt.savefig(os.path.join(self.results_dir, 'top_correlations.png'), dpi=300)
            print(f"Correlation bar chart saved to {os.path.join(self.results_dir, 'top_correlations.png')}")
        plt.close()

        for category, features in FEATURE_CATEGORIES.items():
            category_features = [f for f in features if f in self.analysis_features]

            if not category_features:
                continue

            category_corr = self.combined_data[category_features + [TARGET]].corr()[TARGET].sort_values(ascending=False)

            category_corr.to_csv(os.path.join(self.results_dir, f'{category}_correlations.csv'))

        #
        if len(self.analysis_features) > 1:

            all_features_with_target = self.analysis_features + [TARGET]
            full_corr_matrix = self.combined_data[all_features_with_target].corr()

            target_correlations = full_corr_matrix[TARGET].drop(TARGET)
            sorted_by_target_corr = target_correlations.abs().sort_values(ascending=False)

            sorted_features = [TARGET] + sorted_by_target_corr.index.tolist()

            sorted_corr_matrix = full_corr_matrix.loc[sorted_features, sorted_features]

            #
            fig_width = max(20, len(sorted_features) * 0.4)
            fig_height = max(12, len(sorted_features) * 0.3)
            plt.figure(figsize=(fig_width, fig_height))

            sns.heatmap(sorted_corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', square=False,
                        linewidths=.5, annot_kws={'size': 8}, vmin=-1, vmax=1)

            plt.title(f'Feature Correlation Matrix including {TARGET}', fontsize=18)

            plt.xticks(rotation=45, ha='right', fontsize=8)
            plt.yticks(fontsize=8)
            plt.tight_layout()

            if save_figures:
                plt.savefig(os.path.join(self.results_dir, 'feature_target_correlation_heatmap.png'), dpi=300)
                print(
                    f"Correlation heatmap including target variable saved to {os.path.join(self.results_dir, 'feature_target_correlation_heatmap.png')}")
            plt.close()

            plt.figure(figsize=(16, 14))
            top_30_corr = sorted_by_target_corr.iloc[:30]  #
            sns.barplot(x=top_30_corr.values, y=top_30_corr.index)
            plt.title(f'Top 30 Features with Highest Absolute Correlation to {TARGET}', fontsize=18)
            plt.xlabel('Absolute Pearson Correlation Coefficient', fontsize=14)
            plt.yticks(fontsize=12)
            plt.xticks(fontsize=12)
            plt.tight_layout()

            if save_figures:
                plt.savefig(os.path.join(self.results_dir, 'top_absolute_correlations.png'), dpi=300)
                print(
                    f"Absolute correlation bar chart saved to {os.path.join(self.results_dir, 'top_absolute_correlations.png')}")
            plt.close()

            plt.figure(figsize=(16, 14))

            top_30_original_corr = target_correlations.loc[sorted_by_target_corr.index[:30]]

            top_30_original_corr_sorted = top_30_original_corr.sort_values(ascending=False)

            colors = ['red' if val < 0 else 'blue' for val in top_30_original_corr_sorted.values]
            sns.barplot(x=top_30_original_corr_sorted.values, y=top_30_original_corr_sorted.index, palette=colors)

            plt.title(f'Top 30 Features with Highest Correlation to {TARGET} (with Sign)', fontsize=18)
            plt.xlabel('Pearson Correlation Coefficient', fontsize=14)
            plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
            plt.yticks(fontsize=12)
            plt.xticks(fontsize=12)
            plt.tight_layout()

            if save_figures:
                plt.savefig(os.path.join(self.results_dir, 'top_correlations_with_sign.png'), dpi=300)
                print(
                    f"Correlation bar chart with signs saved to {os.path.join(self.results_dir, 'top_correlations_with_sign.png')}")
            plt.close()

            #
            if len(self.analysis_features) > 30:
                corr_features = sorted_by_target_corr.index[:30]
            else:
                corr_features = self.analysis_features

            corr_matrix = self.combined_data[corr_features].corr()
            plt.figure(figsize=(22, 20))
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', square=True,
                        linewidths=.5, annot_kws={'size': 10})
            plt.title('Feature Correlation Matrix (Top Features)', fontsize=20)
            plt.tight_layout()

            if save_figures:
                plt.savefig(os.path.join(self.results_dir, 'correlation_matrix.png'), dpi=300)
                print(
                    f"Feature correlation matrix heatmap saved to {os.path.join(self.results_dir, 'correlation_matrix.png')}")
            plt.close()

        print("Correlation analysis completed")
        return correlations

    def feature_selection(self, methods=['correlation', 'random_forest', 'rfe', 'mutual_info'], save_results=True):

        if self.combined_data is None or self.analysis_features is None:
            print("Please load and preprocess the data first.")
            return

        print("Starting feature selection...")


        if TARGET not in self.combined_data.columns:
            print(f"Target variable {TARGET} does not exist in the data.")
            return


        X = self.combined_data[self.analysis_features]
        y = self.combined_data[TARGET]

        #
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

        selected_features = {}


        if 'correlation' in methods:
            corr = X.corrwith(y).abs().sort_values(ascending=False)
            selected_features['correlation'] = corr[corr > 0.2].index.tolist()  # Select features with correlation greater than 0.2
            print(f"Number of features selected based on correlation: {len(selected_features['correlation'])}")


        if 'random_forest' in methods:
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_scaled, y)
            importances = pd.Series(rf.feature_importances_, index=X.columns)
            importances = importances.sort_values(ascending=False)

            n_features = max(1, int(len(X.columns) * 0.3))
            selected_features['random_forest'] = importances.iloc[:n_features].index.tolist()
            print(f"Number of features selected based on random forest: {n_features}")

            plt.figure(figsize=(16, 14))  
            top_importances = importances.iloc[:20]
            sns.barplot(x=top_importances.values, y=top_importances.index)
            plt.title('Random Forest Feature Importance (Top 20)', fontsize=18)
            plt.xlabel('Importance Score', fontsize=14)
            plt.yticks(fontsize=12)
            plt.xticks(fontsize=12)
            plt.tight_layout()
            if save_results:
                plt.savefig(os.path.join(self.results_dir, 'random_forest_importance.png'), dpi=300)
            plt.close()


        if 'rfe' in methods:
            lr = LinearRegression()

            n_features = min(50, len(X.columns))
            rfe = RFE(estimator=lr, n_features_to_select=n_features, step=1)
            rfe.fit(X_scaled, y)
            selected_features['rfe'] = X.columns[rfe.support_].tolist()
            print(f"Number of features selected based on RFE: {n_features}")


        if 'mutual_info' in methods:

            mi = mutual_info_regression(X_scaled, y)
            mi_series = pd.Series(mi, index=X.columns).sort_values(ascending=False)

            n_features = max(1, int(len(X.columns) * 0.3))
            selected_features['mutual_info'] = mi_series.iloc[:n_features].index.tolist()
            print(f"Number of features selected based on mutual information: {n_features}")


        if save_results:
            for method, features in selected_features.items():
                with open(os.path.join(self.results_dir, f'selected_features_{method}.txt'), 'w', encoding='utf-8') as f:
                    f.write('\n'.join(features))


        if save_results and len(selected_features) > 1:
            plt.figure(figsize=(16, 12))  

            all_features = list(set([f for features in selected_features.values() for f in features]))


            selection_matrix = pd.DataFrame(0, index=all_features, columns=selected_features.keys())
            for method, features in selected_features.items():
                for feature in features:
                    selection_matrix.loc[feature, method] = 1

            selection_counts = selection_matrix.sum(axis=1).sort_values(ascending=False)
            selection_matrix = selection_matrix.loc[selection_counts.index]

            plt.figure(figsize=(16, 12))  
            sns.heatmap(selection_matrix, cmap='coolwarm', annot=False, cbar_kws={'label': 'Selected'})
            plt.title('Comparison of Feature Selection Results', fontsize=18)
            plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, 'feature_selection_comparison.png'), dpi=300)
            plt.close()

        print("Feature selection completed")
        return selected_features


if __name__ == "__main__":
    analyzer = AnnualFeatureAnalyzer()
    analyzer.load_data()
    analyzer.preprocess_data()
    correlations = analyzer.correlation_analysis(save_figures=True)
    selected_features = analyzer.feature_selection(save_results=True)
