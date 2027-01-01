"""Exercise result ingestion with the public ArviZ interface."""

from types import SimpleNamespace

import arviz as az
import jax
import numpy as np
from numpyro import infer
import pytest
import xarray as xr

from pysersic.results import PySersicResults, parse_multi_results
from pysersic.priors import PySersicMultiPrior, base_profile_params


@pytest.fixture
def result():
    image = np.ones((3, 3))
    return PySersicResults(image, image, image / 9, None, None)


def test_quantiles_and_model_extraction(result):
    draws = np.arange(24.).reshape(2, 12)
    data = az.from_dict({'posterior': {'flux': draws, 'flux_base': draws,
                                       'model': np.ones((2, 12, 2, 3, 3))}})
    stats = xr.Dataset({'diverging': (('chain', 'draw'), np.zeros((2, 12), dtype=bool))})
    data['sample_stats'] = xr.DataTree(stats)
    result.idata = result._parse_injested_data(data)
    assert set(result.idata.posterior.data_vars) == {'flux'}
    assert set(result.idata.posterior.sizes) == {'chain', 'draw'}
    assert 'sample_stats' in result.idata
    assert result.models.shape == (2, 12, 2, 3, 3)
    np.testing.assert_allclose(result.retrieve_param_quantiles()['flux'], np.quantile(draws, [.16, .5, .84]))
    assert isinstance(result.get_chains(), xr.Dataset)
    assert result.get_chains()['flux'].shape == (24,)


def test_svi_ingestion_and_resampling(result):
    class Guide:
        def sample_posterior(self, rkey, params, sample_shape):
            return {'flux': np.arange(sample_shape[0], dtype=float)}

    state = {'guide': Guide(), 'model': None, 'svi_result': SimpleNamespace(params={})}
    result.injest_data(svi_res_dict=state, num_sample=7)
    assert result.idata.posterior['flux'].shape == (1, 7)
    assert result.retrieve_med_std()['flux'][0] == 3.
    extra = result.sample_posterior(11)
    assert extra.posterior['flux'].shape == (1, 11)


def test_multi_source_preserves_coordinates(result):
    catalog = {'x': [1.], 'y': [1.], 'flux': [10.], 'r': [1.], 'type': ['pointsource']}
    result.prior = PySersicMultiPrior(catalog)
    names = base_profile_params['pointsource']
    dataset = xr.Dataset({f'{name}_0': (('chain', 'draw'), np.ones((1, 4))) for name in names},
                         coords={'chain': [7], 'draw': [10, 11, 12, 13]})
    result.idata = xr.DataTree.from_dict({'posterior': dataset})
    subset = parse_multi_results(result, 0)
    np.testing.assert_array_equal(subset.idata.posterior.chain, [7])
    np.testing.assert_array_equal(subset.idata.posterior.draw, [10, 11, 12, 13])
    assert set(subset.idata.posterior.data_vars) == set(names)


def test_numpyro_ingestion(result):
    import numpyro
    from numpyro import distributions as dist

    def model():
        flux = numpyro.sample('flux', dist.Normal(2., .1))
        numpyro.deterministic('twice_flux', 2 * flux)

    sampler = infer.MCMC(infer.NUTS(model), num_warmup=8, num_samples=8, progress_bar=False)
    sampler.run(jax.random.PRNGKey(3))
    result.injest_data(sampler=sampler)
    assert 'sample_stats' in result.idata
    assert result.retrieve_med_std()['flux'].shape == (2,)
    np.testing.assert_allclose(result.get_chains()['twice_flux'], 2 * result.get_chains()['flux'])
