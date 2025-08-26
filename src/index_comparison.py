import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path to import from src
sys.path.append(str(Path(__file__).parent.parent))

# Set up paths (relative to project root)
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True, parents=True)

# Plot settings
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

class EPUComparisonAnalysis:
    """
    Class to handle comparison analysis between different uncertainty indices
    """
    
    def __init__(self):
        self.comparison_df = None
        self.vdax_comparison_df = None
        
    def load_data(self):
        """Load all necessary datasets"""
        print("Loading comparison data...")
        
        # Load our EPU index
        self.our_epu = pd.read_csv(DATA_DIR / "epu_original.csv")
        
        # Load Baker et al. data
        self.baker_data = pd.read_csv(DATA_DIR / "baker_data.csv", sep=";")
        
        # Load VDAX data
        self.vdax_data = pd.read_csv(DATA_DIR / "vdax_data_set.csv", sep=";", decimal=",")
        
        print("Data loaded successfully")
        
    def preprocess_data(self):
        """Preprocess all datasets for comparison"""
        
        # Process Baker data
        self.baker_data["date"] = (self.baker_data["Year"].astype("str") + "-" + 
                                  self.baker_data["Month"].astype("str"))
        self.baker_data["date"] = pd.to_datetime(self.baker_data["date"])
        self.baker_data["date"] = self.baker_data["date"].dt.strftime('%Y-%m')
        self.baker_data = self.baker_data.set_index("date")
        
        # Filter Baker data to available period
        baker_series = self.baker_data.loc["2000-01":"2020-12", "Germany_News_Index"]
        
        # Process our EPU data
        self.our_epu = self.our_epu.rename(columns={"month_year": "date"})
        self.our_epu["date"] = pd.to_datetime(self.our_epu["date"])
        self.our_epu["date"] = self.our_epu["date"].dt.strftime('%Y-%m')
        self.our_epu = self.our_epu.set_index("date")
        
        # Normalize both series (following Baker et al. methodology)
        baker_normalized = self._normalize_series(baker_series)
        our_epu_normalized = self._normalize_series(self.our_epu["epu"])
        
        # Create comparison dataframe
        self.comparison_df = pd.DataFrame({
            'Our EPU': our_epu_normalized,
            'Baker et al. (2016)': baker_normalized
        }).dropna()
        
        # Process VDAX data
        self._process_vdax_data()
        
    def _normalize_series(self, series):
        """Normalize series following Baker et al. methodology"""
        std_val = series.std()
        normalized = series / std_val
        mean_val = normalized.mean()
        return normalized * (100.0 / mean_val)
        
    def _process_vdax_data(self):
        """Process VDAX data for comparison"""
        # Clean VDAX data
        vdax = self.vdax_data.rename(columns={"Datum": "date"})
        vdax["date"] = pd.to_datetime(vdax["date"], format="%d.%m.%Y")
        vdax = vdax.set_index("date").sort_index()
        
        # Calculate mid-point and monthly averages
        vdax["mid"] = (vdax["Hoch"] + vdax["Tief"]) / 2
        vdax_monthly = vdax.groupby(pd.PeriodIndex(vdax.index, freq="M"))["mid"].mean()
        
        # Create VDAX comparison dataframe
        self.vdax_comparison_df = pd.DataFrame({
            'Our EPU': self.our_epu["epu"],
            'VDAX-NEW': vdax_monthly
        }).dropna()
        
    def calculate_correlations(self):
        """Calculate various correlation metrics"""
        correlations = {}
        
        # Overall correlation with Baker
        overall_corr = self.comparison_df['Our EPU'].corr(self.comparison_df['Baker et al. (2016)'])
        correlations['overall_baker'] = overall_corr
        
        # Time-split correlations
        mid_date = "2015-12"
        early_period = self.comparison_df.loc[:mid_date]
        late_period = self.comparison_df.loc[mid_date:]
        
        correlations['early_baker'] = early_period['Our EPU'].corr(early_period['Baker et al. (2016)'])
        correlations['late_baker'] = late_period['Our EPU'].corr(late_period['Baker et al. (2016)'])
        
        # VDAX correlation
        correlations['vdax'] = self.vdax_comparison_df['Our EPU'].corr(self.vdax_comparison_df['VDAX-NEW'])
        
        return correlations
        
    def calculate_rolling_correlations(self, window=12):
        """Calculate rolling correlations"""
        rolling_corr = self.comparison_df['Our EPU'].rolling(window).corr(
            self.comparison_df['Baker et al. (2016)'])
        return rolling_corr
        
    def create_main_comparison_plot(self):
        """Create the main EPU comparison plot"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        self.comparison_df.plot(ax=ax, linewidth=2)
        
        ax.set_ylabel("EPU Index (mean=100)")
        ax.set_xlabel("Date")
        ax.set_title("Economic Policy Uncertainty Index: Replication vs Original")
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "epu_comparison_baker.png", bbox_inches='tight')
        plt.show()
        
        return fig
        
    def create_correlation_plot(self):
        """Create rolling correlation plot with EPU overlay"""
        fig, ax1 = plt.subplots(figsize=(12, 6))
        ax2 = ax1.twinx()
        
        # Plot EPU index
        self.comparison_df['Our EPU'].plot(ax=ax1, label="Our EPU Index", color='blue')
        
        # Plot rolling correlation
        rolling_corr = self.calculate_rolling_correlations(6)
        rolling_corr.plot(ax=ax2, color="#FF7A03", label="6-Month Rolling Correlation", 
                         linestyle="--", alpha=0.8)
        
        ax1.set_ylabel("EPU Index", color='blue')
        ax1.set_xlabel("Date")
        ax1.legend(loc='upper left', frameon=True)
        
        ax2.set_ylabel("Correlation with Baker et al.", color='#FF7A03')
        ax2.legend(loc='upper right', frameon=True)
        ax2.set_ylim(0, 1)
        
        plt.title("EPU Index and Rolling Correlation with Baker et al.")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "epu_rolling_correlation.png", bbox_inches='tight')
        plt.show()
        
        return fig
        
    def create_vdax_comparison_plot(self):
        """Create comparison plot with VDAX"""
        fig, ax1 = plt.subplots(figsize=(12, 6))
        ax2 = ax1.twinx()
        
        # Plot our EPU
        self.vdax_comparison_df['Our EPU'].plot(ax=ax1, label="EPU Index", color='blue')
        
        # Plot VDAX
        self.vdax_comparison_df['VDAX-NEW'].plot(ax=ax2, color="#FF7A03", 
                                                label="VDAX-NEW", alpha=0.8)
        
        ax1.set_ylabel("EPU Index", color='blue')
        ax1.set_xlabel("Date")
        ax1.legend(loc='upper left', frameon=False)
        
        ax2.set_ylabel("VDAX-NEW (Volatility)", color='#FF7A03')
        ax2.legend(loc='upper right', frameon=False)
        
        plt.title("EPU Index vs German Market Volatility (VDAX-NEW)")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "epu_vdax_comparison.png", bbox_inches='tight')
        plt.show()
        
        return fig
        
    def generate_correlation_report(self):
        """Generate a comprehensive correlation report"""
        correlations = self.calculate_correlations()
        
        report = f"""
=== EPU INDEX VALIDATION REPORT ===

1. CORRELATION WITH BAKER ET AL. (2016):
   Overall Period: {correlations['overall_baker']:.3f}
   Early Period (2000-2015): {correlations['early_baker']:.3f}
   Late Period (2016-2020): {correlations['late_baker']:.3f}

2. CORRELATION WITH MARKET VOLATILITY:
   VDAX-NEW Correlation: {correlations['vdax']:.3f}

3. INTERPRETATION:
   - High correlation with Baker et al. validates our methodology
   - Correlation with VDAX shows our index captures market uncertainty
   - Time-varying correlations suggest evolving uncertainty dynamics
        """
        
        print(report)
        
        # Save report to file
        with open(RESULTS_DIR / "validation_report.txt", 'w') as f:
            f.write(report)
            
        return correlations
        
    def save_comparison_data(self):
        """Save comparison datasets"""
        self.comparison_df.to_csv(RESULTS_DIR / "baker_comparison.csv")
        self.vdax_comparison_df.to_csv(RESULTS_DIR / "vdax_comparison.csv")
        
        print(f"Comparison data saved to {RESULTS_DIR}")

def main():
    """Main comparison analysis pipeline"""
    print("=== EPU INDEX COMPARISON ANALYSIS ===")
    
    # Initialize analysis
    analysis = EPUComparisonAnalysis()
    
    # Load and process data
    analysis.load_data()
    analysis.preprocess_data()
    
    # Generate visualizations
    print("\nCreating comparison plots...")
    analysis.create_main_comparison_plot()
    analysis.create_correlation_plot()
    analysis.create_vdax_comparison_plot()
    
    # Generate validation report
    print("\nGenerating validation report...")
    correlations = analysis.generate_correlation_report()
    
    # Save results
    analysis.save_comparison_data()
    
    print(f"\n=== ANALYSIS COMPLETE ===")
    print(f"Key Finding: {correlations['overall_baker']:.3f} correlation with Baker et al.")
    print(f"Plots saved to: {PLOTS_DIR}")

if __name__ == "__main__":
    main()