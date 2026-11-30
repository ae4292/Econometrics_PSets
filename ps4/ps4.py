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