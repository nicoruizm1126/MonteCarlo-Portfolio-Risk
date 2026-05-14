# MonteCarlo-Portfolio-Risk
Monte Carlo Simulation - Multi-asset portfolio simulation
#import the necessary databases
import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt


data = yf.download(['DIA', 'VOO', 'ONEQ', 'NVDA'], start='2019-01-01', end='2024-01-01', auto_adjust=True)['Close']

returns = data.pct_change().dropna()
mean_returns = returns.mean()
cov_matrix = returns.cov()

weights = [0.4747, 0.3608, 0.1461, 0.0182] # weights of the portfolio


num_simulations = 1000 # how many simulations are going to be run
num_days = 252  # one trading year

np.random.seed(50) #ensures that everytime the code is being run it outputs the same "random" results

results = np.zeros((num_simulations, num_days))

for i in range(num_simulations):
    daily_returns = np.random.multivariate_normal(mean_returns, cov_matrix, num_days)
    portfolio_returns = daily_returns @ weights
    price_path = np.cumprod(1 + portfolio_returns)
    results[i] = price_path

final_values = [path[-1] for path in results]  # growth multiplier vs starting $1
print(f"Median outcome:    {np.percentile(final_values, 50):.2f}x")
print(f"10th percentile:   {np.percentile(final_values, 10):.2f}x")  # bad scenario
print(f"90th percentile:   {np.percentile(final_values, 90):.2f}x")  # good scenario



plt.figure(figsize=(12, 6))
for path in results:
    plt.plot(path, alpha=0.05, color='steelblue')
plt.title('Monte Carlo Simulation — Portfolio Paths')
plt.xlabel('Trading Days')
plt.ylabel('Portfolio Value (starting at 1.0)')
plt.show()


# Find best and worst scenarios
best_idx = np.argmax(final_values)
worst_idx = np.argmin(final_values)

# Plot all paths
plt.figure(figsize=(12, 6))
for i, path in enumerate(results):
    if i != best_idx and i != worst_idx:
        plt.plot(path, alpha=0.05, color='steelblue')

# Highlight best and worst on top
plt.plot(results[best_idx], color='#5af0a0', linewidth=2.5, label=f'Best:  {final_values[best_idx]:.2f}x')
plt.plot(results[worst_idx], color='#f0605a', linewidth=2.5, label=f'Worst: {final_values[worst_idx]:.2f}x')

plt.title('Monte Carlo Simulation — Portfolio Paths')
plt.xlabel('Trading Days')
plt.ylabel('Portfolio Value (starting at 1.0)')
plt.legend(loc='upper left')
plt.show()

# Print summary
print(f"\n--- Scenario Summary ---")
print(f"Best case:   {final_values[best_idx]:.2f}x  (+{(final_values[best_idx]-1)*100:.1f}%)")
print(f"Worst case:  {final_values[worst_idx]:.2f}x  ({(final_values[worst_idx]-1)*100:.1f}%)")
print(f"Median:      {np.percentile(final_values, 50):.2f}x")

final_values = np.array(final_values)  #  convert once so percentile math is clean

print(f"Median outcome:    {np.percentile(final_values, 50):.2f}x")
print(f"10th percentile:   {np.percentile(final_values, 10):.2f}x")
print(f"90th percentile:   {np.percentile(final_values, 90):.2f}x")


#performs a percentile summary for valuable insights
initial_investment = 10_000  # change this to your actual amount

print(f"\n── Percentile Summary (starting {initial_investment:,}) ──")
for p in [5, 10, 25, 50, 75, 90, 95]:
    multiplier  = np.percentile(final_values, p)
    final_value = initial_investment * multiplier
    gain_loss   = final_value - initial_investment
    sign        = "+" if gain_loss >= 0 else ""
    print(f"  {p:>3}th pct:  {multiplier:.2f}x  →  {final_value:>10,.0f}  ({sign}{gain_loss:,.0f})")
    
