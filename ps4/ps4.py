#%%
import pandas as pd
import numpy as np
# %%
ccapm = pd.read_excel('ccapm.xlsx', header=None)
ccapm.columns = ['cratio','rrate','e']
ccapm['cratio_l'] = ccapm['cratio'].shift(1)
ccapm['rrate_l'] = ccapm['rrate'].shift(1)
ccapm['e_l'] = ccapm['e'].shift(1)
ccapm.dropna(inplace=True)
# %%
from statsmodels.sandbox.regression.gmm import GMM
exog = ccapm[['cratio','rrate']]
endog = np.ones(len(ccapm))
instruments = np.column_stack([endog,ccapm['cratio_l'],ccapm['rrate_l'],ccapm['e_l']])
# %%
class Euler(GMM):
    def momcond(self, params):
        beta, gamma = params
        u = beta * self.exog[:, 0]**(-gamma) * self.exog[:, 1] - 1
        return self.instrument * u[:, None]       # n x 4

mod = Euler(endog=endog, exog=exog, instrument=instruments, k_moms=4, k_params=2)
res = mod.fit(start_params=np.array([1.0, 1.0]), maxiter=2, optim_method="bfgs")
beta, gamma = res.params
print(f'Beta: {beta}, Gamma:{gamma}')
# %%
res_hac = mod.fit(start_params=np.array([1.0, 1.0]),
                   maxiter=2,
                   weights_method='hac',
                   wargs={'maxlag': 5})
beta, gamma = res_hac.params
print(f'Beta: {beta}, Gamma:{gamma}')

# %%
R = np.array([[1, 0]])
q = np.array([0.98])        
print(res.wald_test((R, q)).pvalue)
print(res_hac.wald_test((R, q)).pvalue)
# %%
# reject the null for both cases as p vlaue is below or signifiance level of 0.05
#%%
## Problem 4
#%%
import statsmodels.api as sm
mw = pd.read_csv('minwage.txt', sep='\t', na_values='.')
mw = mw.dropna()
mw['fte'] = mw['empft'] + mw['nmgrs'] + 0.5 * mw['emppt']
mw['fte2'] = mw['empft2'] + mw['nmgrs2'] + 0.5 * mw['emppt2']
mw['dfte'] = mw['fte2'] - mw['fte']
print(len(mw))
#%%
## Part 4a
#%%
table = mw.groupby('state')[['fte', 'fte2']].mean().T
table.columns = ['PA', 'NJ']
table.index = ['Before', 'After']
table['Diffs'] = table['NJ'] - table['PA']
table.loc['Diffs'] = table.loc['After'] - table.loc['Before']
print(table)
#%%
## Part 4b
#%%
before = mw[['state', 'fte']].assign(after=0)
after = mw[['state', 'fte2']].rename(columns={'fte2': 'fte'}).assign(after=1)
stacked = pd.concat([before, after])
stacked['state_after'] = stacked['state'] * stacked['after']

X = sm.add_constant(stacked[['state', 'after', 'state_after']])
dd = sm.OLS(stacked['fte'], X).fit(cov_type='cluster', cov_kwds={'groups': stacked.index})
print(dd.params)
#%%
# The regression estimate is 2.277, the same as in part a. The minimum wage increase did not decrease employment in NJ.
#%%
## Part 4c
#%%
chains = pd.get_dummies(mw['chain'], prefix='chain', drop_first=True, dtype=float)
X = sm.add_constant(pd.concat([mw[['state', 'own']], chains], axis=1))
dd_controls = sm.OLS(mw['dfte'], X).fit(cov_type='HC1')
print(dd_controls.params)
#%%
# The DD estimate is 2.282 compared to 2.277, so they are roughly the same.
#%%
## Part 4d
#%%
mw['gap'] = 0.0
low_wage_nj = (mw['state'] == 1) & (mw['wagest'] < 5.05)
mw.loc[low_wage_nj, 'gap'] = (5.05 - mw['wagest']) / mw['wagest']

gap_model = sm.OLS(mw['dfte'], sm.add_constant(mw['gap'])).fit(cov_type='HC1')
print(gap_model.params)

mean_gap_nj = mw.loc[mw['state'] == 1, 'gap'].mean()
print(f'Mean gap NJ: {mean_gap_nj}, mean gap * coef: {mean_gap_nj * gap_model.params["gap"]}')
#%%
# Mean gap times the coefficient is 1.78. It should be the same as the gap measures how much NJ restaurants raise wages. It is close to the Diff-in-Diff of 2.28.
#%%
## Part 4e
#%%
X = sm.add_constant(pd.concat([mw[['gap', 'state', 'own']], chains], axis=1))
gap_controls = sm.OLS(mw['dfte'], X).fit(cov_type='HC1')
print(gap_controls.params)
print(gap_controls.t_test('state = 0').pvalue)
#%%
# Since the p-value is 0.61, we fail to reject.  This tests if NJ restaurants changed employees differently from PA restaurants controlling for wage.
