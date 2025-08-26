import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path to import from src
sys.path.append(str(Path(__file__).parent.parent))
from src.epu_index import EPUIndex

# Set up paths (relative to project root)
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True, parents=True)

def load_data():
    """Load the newspaper and reference data"""
    print("Loading data...")
    
    # Load Handelsblatt articles
    news_df = pd.read_csv(DATA_DIR / "handelsblatt.csv")
    print(f"Loaded {len(news_df)} Handelsblatt articles")
    
    # Load Baker et al. reference data
    baker_df = pd.read_csv(DATA_DIR / "baker_data.csv", sep=";")
    print(f"Loaded Baker reference data: {len(baker_df)} observations")
    
    return news_df, baker_df

def preprocess_baker_data(baker_df):
    """Preprocess Baker et al. data for comparison"""
    # Create period index
    periods = pd.PeriodIndex([f"{year}-{month:02d}" 
                             for year, month in zip(baker_df['Year'], baker_df['Month'])], 
                            freq='M')
    baker_df.index = periods
    
    # Filter by period range
    start_period = pd.Period('2000-01', freq='M')
    end_period = pd.Period('2020-12', freq='M')
    
    mask = (baker_df.index >= start_period) & (baker_df.index <= end_period)
    baker_series = baker_df.loc[mask, "Germany_News_Index"]
    
    # Normalize
    std_val = baker_series.std()
    normalized = baker_series / std_val
    mean_val = normalized.mean()
    
    return normalized * (100.0 / mean_val)

def analyze_articles(news_df):
    """Basic analysis of article data"""
    print("\n=== Article Analysis ===")
    
    # Convert dates
    news_df['date'] = pd.to_datetime(news_df['date'])
    
    # Article length statistics
    text_lengths = news_df['text_clean'].str.len()
    print(f"Average article length: {text_lengths.mean():.0f}±{text_lengths.std():.0f} characters")
    print(f"Article length range: {text_lengths.min()} - {text_lengths.max()}")
    
    # Time coverage
    print(f"Data coverage: {news_df['date'].min()} to {news_df['date'].max()}")
    
    # Monthly article counts
    monthly_counts = news_df.groupby(news_df['date'].dt.to_period('M')).size()
    print(f"Average monthly articles: {monthly_counts.mean():.1f}")
    
    return monthly_counts

def create_epu_index(news_df):
    """Create EPU index using our methodology"""
    print("\n=== Creating EPU Index ===")
    
    # Initialize EPU calculator
    epu_calc = EPUIndex(news_df)
    
    # Calculate index
    index_df = epu_calc.calculate_monthly_index()
    print(f"EPU articles found: {len(epu_calc.processed_df)} out of {len(news_df)}")
    print(f"Coverage: {len(epu_calc.processed_df)/len(news_df)*100:.2f}%")
    
    # Get summary statistics
    stats = epu_calc.get_summary_stats()
    print(f"EPU Index Stats:")
    print(f"  Mean: {stats['mean']:.2f}")
    print(f"  Std:  {stats['std']:.2f}")
    print(f"  Range: {stats['min']:.2f} - {stats['max']:.2f}")
    
    return epu_calc, index_df

def compare_indices(our_index_df, baker_series):
    """Compare our index with Baker et al."""
    print("\n=== Index Comparison ===")
    
    # Align the series
    our_series = our_index_df.set_index('date')['epu_index']
    our_series.index = our_series.index.astype(str)
    baker_series.index = baker_series.index.astype(str)
    
    # Find common period
    common_dates = our_series.index.intersection(baker_series.index)
    our_aligned = our_series.loc[common_dates]
    baker_aligned = baker_series.loc[common_dates]
    
    # Calculate correlation
    correlation = our_aligned.corr(baker_aligned)
    print(f"Correlation with Baker et al.: {correlation:.3f}")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame({
        'Our EPU': our_aligned,
        'Baker EPU': baker_aligned
    })
    
    return comparison_df, correlation

def create_visualizations(our_index_df, comparison_df):
    """Create and save visualizations"""
    print("\n=== Creating Visualizations ===")
    
    plt.style.use('default')
    
    # 1. Our EPU Index
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    ax.plot(pd.to_datetime(our_index_df['date'].astype(str)), 
            our_index_df['epu_index'], 
            linewidth=2, label='EPU Index')
    ax.set_title('Economic Policy Uncertainty Index (Handelsblatt Replication)')
    ax.set_xlabel('Date')
    ax.set_ylabel('EPU Index (mean=100)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'epu_index.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Comparison with Baker
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    comparison_df.plot(ax=ax, linewidth=2)
    ax.set_title('EPU Index Comparison: Our Replication vs Baker et al.')
    ax.set_xlabel('Date')
    ax.set_ylabel('EPU Index (mean=100)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'epu_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def save_results(our_index_df, comparison_df, correlation):
    """Save results to files"""
    print("\n=== Saving Results ===")
    
    # Save our EPU index
    our_index_df.to_csv(RESULTS_DIR / 'epu_index.csv', index=False)
    print(f"Saved EPU index to {RESULTS_DIR / 'epu_index.csv'}")
    
    # Save comparison
    comparison_df.to_csv(RESULTS_DIR / 'epu_comparison.csv')
    print(f"Saved comparison to {RESULTS_DIR / 'epu_comparison.csv'}")
    
    # Save summary statistics
    summary = {
        'correlation_with_baker': correlation,
        'our_index_mean': our_index_df['epu_index'].mean(),
        'our_index_std': our_index_df['epu_index'].std(),
        'coverage_start': our_index_df['date'].min(),
        'coverage_end': our_index_df['date'].max(),
        'total_months': len(our_index_df)
    }
    
    pd.Series(summary).to_csv(RESULTS_DIR / 'summary_stats.csv')
    print(f"Saved summary stats to {RESULTS_DIR / 'summary_stats.csv'}")

def main():
    """Main analysis pipeline"""
    print("=== EPU Index Analysis ===")
    print("Replicating Baker, Bloom, Davis (2016) methodology")
    
    try:
        # Load data
        news_df, baker_df = load_data()
        
        # Analyze articles
        monthly_counts = analyze_articles(news_df)
        
        # Preprocess Baker data
        baker_series = preprocess_baker_data(baker_df)
        
        # Create our EPU index
        epu_calc, our_index_df = create_epu_index(news_df)
        
        # Compare with Baker
        comparison_df, correlation = compare_indices(our_index_df, baker_series)
        
        # Create visualizations
        create_visualizations(our_index_df, comparison_df)
        
        # Save results
        save_results(our_index_df, comparison_df, correlation)
        
        print(f"\n=== Analysis Complete ===")
        print(f"Final correlation with Baker et al.: {correlation:.3f}")
        
    except Exception as e:
        print(f"Error in analysis: {e}")
        raise

if __name__ == "__main__":
    main()