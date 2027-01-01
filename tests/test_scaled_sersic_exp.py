from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.convolution import Gaussian2DKernel
from numpyro import distributions as dist, handlers, infer, optim
from pysersic import FitSingle, priors, rendering
from pysersic.multiband import FitMultiBandPoly, FitMultiBandBSpline


@pytest.fixture(scope='module')
def make_fitter():
    psf = Gaussian2DKernel(0.8, x_size=5, y_size=5).array
    renderer = rendering.MoGFourierRenderer((16, 16), psf)
    truth = dict(xc=7.5, yc=7.5, flux=100., f_1=0.4, r_eff_2=3.,
                 r_eff_1=1.35, n=2.5, ellip_1=0.15, ellip_2=0.3, theta=0.7)
    image = np.asarray(renderer.render_source(truth, 'sersic_exp'))
    rms = np.full(image.shape, 0.1)
    image = image + np.random.default_rng(42).normal(scale=rms)

    def make(low=0.5, high=6., suffix='', r_eff_1_minimum=None):
        prior = priors.ScaledSersicExpPrior(suffix=suffix, r_eff_1_minimum=r_eff_1_minimum)
        for name, scale in [('xc', 0.1), ('yc', 0.1), ('flux', 5.)]:
            prior.set_gaussian_prior(name, truth[name], scale)
        for name, bounds in dict(f_1=(0.25, 0.55), n=(1.5, 3.5), v_1=(0., 1.),
                                 ellip_2=(0.15, 0.45), theta=(0.4, 1.), u_1=(0., 1.)).items():
            prior.set_uniform_prior(name, *bounds)
        prior.set_uniform_prior('r_eff_2', low, high)
        return FitSingle(image, rms, psf, prior, renderer=rendering.MoGFourierRenderer)
    return make


def test_independent_r_eff_1_floor(make_fitter):
    prior = make_fitter(low=10., high=20., r_eff_1_minimum=.5).prior
    prior = priors.update_prior_suffix(prior, '_a')
    draws = infer.Predictive(prior, num_samples=256)(jax.random.PRNGKey(42))
    np.testing.assert_allclose(draws['r_eff_1_a'], .5 + draws['u_1_a'] * (draws['r_eff_2_a'] - .5), rtol=1e-6)
    assert np.min(draws['r_eff_1_a']) < 5.
    assert np.all(draws['r_eff_1_a'] >= .5)
    assert np.all(draws['r_eff_1_a'] <= draws['r_eff_2_a'])
    with pytest.raises(ValueError, match='below r_eff_1_minimum'):
        prior.set_uniform_prior('r_eff_2', .1, 20.)
    with pytest.raises(ValueError, match='cannot exceed'):
        prior.with_r_eff_1_minimum(11.)
    for floor in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match='finite and positive'):
            prior.with_r_eff_1_minimum(floor)
    reset = prior.with_r_eff_1_minimum(None)
    assert reset.r_eff_1_floor == 10.
    assert prior.r_eff_1_floor == .5


def test_explicit_floor_gradients(make_fitter):
    prior = make_fitter(low=10., high=20., r_eff_1_minimum=.5).prior
    def r_eff_1(radius, fraction):
        return handlers.condition(handlers.seed(prior, 0), {'r_eff_2': radius, 'u_1': fraction})()['r_eff_1']
    np.testing.assert_allclose(jax.jit(r_eff_1)(12., .4), 5.1)
    np.testing.assert_allclose(jax.grad(r_eff_1, argnums=(0, 1))(12., .4), (.4, 11.5))


@pytest.mark.parametrize('kind', ['uniform', 'truncated', 'custom', 'decreasing', 'shifted_lognormal'])
@pytest.mark.parametrize('low', [0.2, 0.5, 1.7])
def test_prior_ordering(make_fitter, kind, low):
    prior = make_fitter().prior
    if kind == 'uniform':
        prior.set_uniform_prior('r_eff_2', low, low + 8.)
    elif kind == 'truncated':
        prior.set_truncated_gaussian_prior('r_eff_2', 5., 2., low=low)
    elif kind == 'custom':
        prior.set_custom_prior('r_eff_2', dist.TruncatedNormal(loc=5., scale=2., low=low))
    elif kind == 'decreasing':
        prior.set_custom_prior('r_eff_2', dist.TransformedDistribution(dist.Uniform(), dist.transforms.AffineTransform(low + 8., -8.)))
    else:
        prior.set_custom_prior('r_eff_2', dist.TransformedDistribution(dist.Normal(1., 0.5), [dist.transforms.ExpTransform(), dist.transforms.AffineTransform(low, 1.)]))
    actual_low, _ = priors.get_scaled_prior_bounds(prior.dist_dict['r_eff_2'])
    assert float(actual_low) == pytest.approx(low, abs=1e-6)
    assert prior.check_vars()
    for seed in (0, 12, 314):
        draws = infer.Predictive(prior, num_samples=1024)(jax.random.PRNGKey(seed))
        r_eff_2, r_eff_1, u = [np.asarray(draws[name]) for name in ('r_eff_2', 'r_eff_1', 'u_1')]
        assert np.all(r_eff_1 >= actual_low)
        assert np.count_nonzero(r_eff_1 > r_eff_2) == 0
        np.testing.assert_allclose(r_eff_1, actual_low + u * (r_eff_2 - actual_low), atol=1e-6, rtol=1e-6)
        assert u.mean() == pytest.approx(0.5, abs=0.04)
        assert 's_1' not in draws


@pytest.mark.parametrize('radius', [0.5, 0.5000001, 3.])
@pytest.mark.parametrize('u', [0., 1e-7, 0.5, 1.])
def test_boundaries_and_gradients(make_fitter, radius, u):
    prior = make_fitter().prior
    def r_eff_1(radius, u):
        return handlers.condition(handlers.seed(prior, 3), {'r_eff_2': radius, 'u_1': u})()['r_eff_1']
    result = jax.jit(r_eff_1)(radius, u)
    assert 0.5 <= result <= radius
    assert np.isfinite(jax.grad(r_eff_1, argnums=(0, 1))(radius, u)).all()


def test_custom_u_and_suffixes(make_fitter):
    prior = make_fitter(suffix='_1').prior
    prior.set_custom_prior('u_1', dist.Beta(2., 5.))
    for suffix in ('_F444W', '_F200W', ''):
        prior = priors.update_prior_suffix(prior, suffix)
        assert prior.check_vars()
        draws = infer.Predictive(prior, num_samples=1024)(jax.random.PRNGKey(20))
        assert np.asarray(draws['u_1' + suffix]).mean() == pytest.approx(2. / 7., abs=0.03)
        assert np.all(draws['r_eff_1' + suffix] >= 0.5)
        assert 'r_eff_1' + suffix not in prior.dist_dict


def test_invalid_configs(make_fitter):
    prior = make_fitter().prior
    for distribution in (dist.Normal(3., 1.), dist.Uniform(-1., 6.)):
        with pytest.raises(ValueError, match='lower support'):
            prior.set_custom_prior('r_eff_2', distribution)
    with pytest.raises(ValueError, match='inside'):
        prior.set_uniform_prior('u_1', -0.1, 1.)
    with pytest.raises(ValueError, match='independent'):
        prior.set_uniform_prior('r_eff_1', 0.5, 3.)
    with pytest.raises(ValueError, match='multisource'):
        priors.PySersicMultiPrior({'type': ['scaled_sersic_exp']})
    prior.dist_dict.pop('n')
    with pytest.raises(ValueError, match='Incomplete'):
        handlers.seed(prior, 0)()


def test_autoprior(make_fitter):
    fitter = make_fitter()
    prior = priors.SourceProperties(fitter.data).generate_prior('scaled_sersic_exp', suffix='_F444W')
    assert prior.check_vars()
    assert 'n_F444W' in prior.dist_dict
    sites = handlers.trace(handlers.seed(prior, 3)).get_trace()
    assert sites['r_eff_1_F444W']['type'] == 'deterministic'


@pytest.mark.parametrize('cls', [rendering.PixelRenderer, rendering.MoGFourierRenderer, rendering.EmulatorFourierRenderer, rendering.HybridRenderer])
@pytest.mark.parametrize('u', [0.1, 0.5, 0.9])
def test_render_equivalence(make_fitter, cls, u):
    fitter = make_fitter()
    params = handlers.condition(handlers.seed(fitter.prior, 4), {'u_1': u})()
    renderer = cls((16, 16), fitter.psf)
    ordinary = renderer.render_source(params, 'sersic_exp')
    scaled = renderer.render_source(params, 'scaled_sersic_exp')
    np.testing.assert_array_equal(ordinary, scaled)


@pytest.mark.parametrize('cls', [FitMultiBandPoly, FitMultiBandBSpline])
@pytest.mark.parametrize('r_eff_2_mode', ['unlinked', 'linked', 'constant'])
@pytest.mark.parametrize('u_mode', ['unlinked', 'linked', 'constant'])
def test_multiband_configurations(make_fitter, cls, r_eff_2_mode, u_mode):
    lows = [0.8, 0.3] if r_eff_2_mode == 'constant' else [0.3, 0.8]
    linked = []
    const = []
    for name, mode in [('r_eff_2', r_eff_2_mode), ('u_1', u_mode)]:
        if mode == 'linked':
            linked.append(name)
        elif mode == 'constant':
            const.append(name)
    mb = cls([make_fitter(low=low) for low in lows], [1., 2.], linked,
             const_params=const, band_names=['a', 'b'], wv_to_save=np.array([1., 1.5, 2.]))
    model = mb.build_model(return_model=True)
    draws = infer.Predictive(model, num_samples=64)(jax.random.PRNGKey(10))
    for band, low in zip(mb.band_names, lows):
        r_eff_2, r_eff_1, u = [np.asarray(draws[f'{name}_{band}']) for name in ('r_eff_2', 'r_eff_1', 'u_1')]
        assert np.all(r_eff_1 >= low)
        assert np.all(r_eff_1 <= r_eff_2)
        np.testing.assert_allclose(r_eff_1, low + u * (r_eff_2 - low), atol=1e-6)
        if u_mode == 'constant':
            np.testing.assert_array_equal(u, draws['u_1'])
    assert np.isfinite(draws['model']).all()
    sites = handlers.trace(handlers.seed(model, 11)).get_trace()
    for i, (band, fitter) in enumerate(zip(mb.band_names, mb.fitter_list)):
        params = {}
        for name in priors.base_profile_params['scaled_sersic_exp']:
            params[name] = sites[f'{name}_{band}']['value'] if f'{name}_{band}' in sites else sites[name]['value']
        params['r_eff_1'] = sites[f'r_eff_1_{band}']['value']
        params['ellip_1'] = sites[f'ellip_1_{band}']['value']
        np.testing.assert_allclose(sites['model']['value'][i], fitter.renderer.render_source(params, 'sersic_exp'), atol=1e-6)


@pytest.mark.parametrize('cls', [FitMultiBandPoly, FitMultiBandBSpline])
def test_multiband_ranges_and_saved_curve(make_fitter, cls):
    fitters = [make_fitter(), make_fitter()]
    mb = cls(fitters, [1., 2.], ['r_eff_2', 'u_1'], band_names=['a', 'b'],
             linked_params_range={'u_1': [0.2, 0.7]}, wv_to_save=np.array([1., 1.5, 2.]))
    draws = infer.Predictive(mb.build_model(), num_samples=32)(jax.random.PRNGKey(12))
    r_eff_1_at_wv = 0.5 + draws['u_1_at_wv'] * (draws['r_eff_2_at_wv'] - 0.5)
    assert np.all(r_eff_1_at_wv >= 0.5)
    assert np.all(r_eff_1_at_wv <= draws['r_eff_2_at_wv'])
    np.testing.assert_allclose(r_eff_1_at_wv[:, 0], draws['r_eff_1_a'], atol=1e-6)
    np.testing.assert_allclose(r_eff_1_at_wv[:, -1], draws['r_eff_1_b'], atol=1e-6)
    assert np.all(draws['u_1_at_wv'] >= 0.2 - 1e-6)
    assert np.all(draws['u_1_at_wv'] <= 0.7 + 1e-6)
    for fitter in fitters:
        fitter.prior.set_truncated_gaussian_prior('r_eff_2', 3., 1., low=0.5)
    with pytest.raises(ValueError, match='finite range'):
        cls(fitters, [1., 2.], ['r_eff_2'], wv_to_save=np.array([1., 2.]))
    cls(fitters, [1., 2.], ['r_eff_2'], linked_params_range={'r_eff_2': [0.5, 6.]}, wv_to_save=np.array([1., 2.]))
    with pytest.raises(ValueError, match='incompatible'):
        cls([make_fitter(low=0.3), make_fitter(low=0.8)], [1., 2.], [], const_params=['r_eff_2'], wv_to_save=np.array([1., 2.]))


@pytest.mark.parametrize('linked', [[], ['u_1'], ['u_1', 'r_eff_2']])
def test_cached_prior_rescaling(make_fitter, monkeypatch, linked):
    import arviz
    import pandas as pd
    fitters = [make_fitter(low=0.3), make_fitter(low=0.8)]
    summary = pd.DataFrame({'mean': [3., 0.5], 'sd': [0.2, 0.1]}, index=['r_eff_2', 'u_1'])
    for fitter in fitters:
        fitter.svi_results = SimpleNamespace(idata=None, prior=SimpleNamespace(suffix=fitter.prior.suffix))
    monkeypatch.setattr(arviz, 'summary', lambda *args, **kwargs: summary)
    mb = FitMultiBandPoly(fitters, [1., 2.], linked, band_names=['a', 'b'],
                         rescale_unlinked_priors=True, wv_to_save=np.array([1., 2.]))
    for fitter in mb.fitter_list:
        assert 'Uniform' in fitter.prior.repr_dict['u_1']
    draws = infer.Predictive(mb.build_model(), num_samples=32)(jax.random.PRNGKey(5))
    for band, low in [('a', 0.3), ('b', 0.8)]:
        assert np.all(draws[f'r_eff_1_{band}'] >= low - 1e-6)


@pytest.mark.parametrize('method', ['map', 'nuts', 'svi'])
def test_single_inference(make_fitter, method):
    fitter = make_fitter()
    model = fitter.build_model()
    if method == 'map':
        draws = fitter.find_MAP(jax.random.PRNGKey(9))
        assert np.sqrt(np.mean(((draws['model'] - fitter.data) / fitter.rms)**2)) < 2.
    elif method == 'nuts':
        mcmc = infer.MCMC(infer.NUTS(model, max_tree_depth=6), num_warmup=300, num_samples=64, num_chains=1, progress_bar=False)
        mcmc.run(jax.random.PRNGKey(10))
        draws = mcmc.get_samples()
        assert not np.any(mcmc.get_extra_fields()['diverging'])
    else:
        guide = infer.autoguide.AutoLowRankMultivariateNormal(model, init_scale=0.05)
        svi = infer.SVI(model, guide, optim.Adam(0.02), infer.TraceMeanField_ELBO(5))
        result = svi.run(jax.random.PRNGKey(11), 250, progress_bar=False)
        assert np.isfinite(result.losses).all()
        draws = guide.sample_posterior(jax.random.PRNGKey(12), result.params, sample_shape=(64,))
    assert np.all(draws['r_eff_1'] >= 0.5)
    assert np.all(draws['r_eff_1'] <= draws['r_eff_2'])
    assert np.isfinite(draws['model']).all()
    np.testing.assert_allclose(draws['r_eff_1'], 0.5 + draws['u_1'] * (draws['r_eff_2'] - 0.5), atol=2e-5)


@pytest.mark.parametrize('cls', [FitMultiBandPoly, FitMultiBandBSpline])
def test_multiband_nuts(make_fitter, cls):
    mb = cls([make_fitter(low=0.3), make_fitter(low=0.8)], [1., 2.], ['r_eff_2', 'u_1'],
             const_params=['xc', 'yc'], band_names=['a', 'b'], wv_to_save=np.array([1., 2.]))
    sampler = infer.MCMC(infer.NUTS(mb.build_model(), max_tree_depth=5), num_warmup=50, num_samples=32, num_chains=1, progress_bar=False)
    sampler.run(jax.random.PRNGKey(4))
    samples = sampler.get_samples()
    for band, low in [('a', 0.3), ('b', 0.8)]:
        assert np.all(samples[f'r_eff_1_{band}'] >= low)
        assert np.all(samples[f'r_eff_1_{band}'] < samples[f'r_eff_2_{band}'])
    assert np.isfinite(sampler.last_state.potential_energy)


@pytest.mark.parametrize('floor', [0., .2])
@pytest.mark.parametrize('kind', ['uniform', 'truncated', 'custom'])
def test_ellipticity_ordering(make_fitter, floor, kind):
    prior = make_fitter().prior
    if kind == 'uniform':
        prior.set_uniform_prior('ellip_2', floor, .8)
    elif kind == 'truncated':
        prior.set_truncated_gaussian_prior('ellip_2', .4, .1, low=floor, high=.8)
    else:
        prior.set_custom_prior('ellip_2', dist.Uniform(floor, .8))
    assert float(prior.ellip_1_minimum) == pytest.approx(floor)
    for seed in (0, 14, 123):
        draws = infer.Predictive(prior, num_samples=128)(jax.random.PRNGKey(seed))
        np.testing.assert_allclose(draws['ellip_1'], floor + draws['v_1'] * (draws['ellip_2'] - floor), atol=1e-7)
        assert np.all(draws['ellip_1'] >= floor)
        assert np.all(draws['ellip_1'] <= draws['ellip_2'])


@pytest.mark.parametrize('ellip_2', [.15, .4])
@pytest.mark.parametrize('fraction', [0., .5, 1.])
def test_ellipticity_gradients(make_fitter, ellip_2, fraction):
    prior = make_fitter().prior
    def ellip_1(ellip_2, fraction):
        return handlers.condition(handlers.seed(prior, 0), {'ellip_2': ellip_2, 'v_1': fraction})()['ellip_1']
    np.testing.assert_allclose(jax.jit(ellip_1)(ellip_2, fraction), .15 + fraction * (ellip_2 - .15), atol=1e-7)
    np.testing.assert_allclose(jax.grad(ellip_1, argnums=(0, 1))(ellip_2, fraction), (fraction, ellip_2 - .15), atol=1e-7)


@pytest.mark.parametrize('param,low,high', [('ellip_2', -.1, .8), ('ellip_2', 0., 1.), ('v_1', -.1, 1.), ('v_1', 0., 1.1)])
def test_invalid_ellipticity_support(make_fitter, param, low, high):
    with pytest.raises(ValueError):
        make_fitter().prior.set_uniform_prior(param, low, high)


def test_independent_ellipticity_rejected(make_fitter):
    with pytest.raises(ValueError, match='v_1'):
        make_fitter().prior.set_uniform_prior('ellip_1', 0., .9)


@pytest.mark.parametrize('cls', [FitMultiBandPoly, FitMultiBandBSpline])
@pytest.mark.parametrize('ellip_2_mode', ['linked', 'constant', 'unlinked'])
@pytest.mark.parametrize('fraction_mode', ['linked', 'constant', 'unlinked'])
def test_multiband_ellipticity(make_fitter, cls, ellip_2_mode, fraction_mode):
    roles = {'ellip_2': ellip_2_mode, 'v_1': fraction_mode}
    linked = [param for param, role in roles.items() if role == 'linked']
    constant = [param for param, role in roles.items() if role == 'constant']
    fitter = cls([make_fitter(), make_fitter()], [1., 2.], linked,
                 const_params=constant, band_names=['a', 'b'], wv_to_save=np.array([1., 1.5, 2.]))
    draws = infer.Predictive(fitter.build_model(return_model=True), num_samples=8)(jax.random.PRNGKey(19))
    for band in ('a', 'b'):
        np.testing.assert_allclose(draws[f'ellip_1_{band}'], .15 + draws[f'v_1_{band}'] * (draws[f'ellip_2_{band}'] - .15), atol=1e-7)
        assert np.all(draws[f'ellip_1_{band}'] <= draws[f'ellip_2_{band}'])


def test_multiband_ellipticity_supports(make_fitter):
    first, second = make_fitter(), make_fitter()
    first.prior.set_uniform_prior('ellip_2', .1, .8)
    second.prior.set_uniform_prior('ellip_2', .2, .7)
    fitter = FitMultiBandPoly([first, second], [1., 2.], ['ellip_2', 'v_1'],
                             band_names=['a', 'b'], wv_to_save=np.array([1., 2.]))
    assert fitter.linked_params_range['ellip_2'] == pytest.approx([.2, .7])
    draws = infer.Predictive(fitter.build_model(return_model=True), num_samples=4)(jax.random.PRNGKey(5))
    for band, floor in [('a', .1), ('b', .2)]:
        np.testing.assert_allclose(draws[f'ellip_1_{band}'], floor + draws[f'v_1_{band}'] * (draws[f'ellip_2_{band}'] - floor), atol=1e-7)
    with pytest.raises(ValueError, match='Constant ellip_2'):
        FitMultiBandPoly([make_fitter(), second], [1., 2.], [], const_params=['ellip_2'])
    with pytest.raises(ValueError, match='Linked ellip_2'):
        FitMultiBandPoly([first, second], [1., 2.], ['ellip_2'], linked_params_range={'ellip_2': [0., .8]})


@pytest.mark.parametrize('cls', [FitMultiBandPoly, FitMultiBandBSpline])
def test_matching_decimal_ranges(make_fitter, cls):
    fitters = [make_fitter(low=.3), make_fitter(low=.3)]
    ranges = {'u_1': [.2, .8], 'v_1': [.2, .8], 'ellip_2': [.2, .8], 'r_eff_2': [.3, 6.]}
    for fitter in fitters:
        for param, bounds in ranges.items():
            fitter.prior.set_uniform_prior(param, *bounds)
    multiband = cls(fitters, [1., 2.], list(ranges), linked_params_range=ranges)
    for param, (low, high) in ranges.items():
        dist = fitters[0].prior.dist_dict[param]
        np.testing.assert_array_equal(multiband.linked_params_range[param], priors.get_scaled_prior_bounds(dist))
        for bounds in ([low - .001, high], [low, high + .001]):
            with pytest.raises(ValueError, match=f'Linked {param}'):
                cls(fitters, [1., 2.], [param], linked_params_range={param: bounds})


@pytest.mark.parametrize('cls', [FitMultiBandPoly, FitMultiBandBSpline])
def test_radius_fraction_support(make_fitter, cls):
    first, second = make_fitter(), make_fitter()
    first.prior.set_uniform_prior('u_1', .2, .6)
    second.prior.set_uniform_prior('u_1', .4, .5)
    fitter = cls([first, second], [1., 2.], ['u_1'], band_names=['a', 'b'])
    assert fitter.linked_params_range['u_1'] == pytest.approx([.4, .5])
    draws = infer.Predictive(fitter.build_model(), num_samples=64)(jax.random.PRNGKey(4))
    for band in ('a', 'b'):
        values = draws['u_1_' + band]
        assert np.all((.4 <= values) & (values <= .5))
    with pytest.raises(ValueError, match='Constant u_1'):
        cls([first, second], [1., 2.], [], const_params=['u_1'])
    cls([second, first], [1., 2.], [], const_params=['u_1'])
    second.prior.set_uniform_prior('u_1', .7, .9)
    with pytest.raises(ValueError, match='Linked u_1'):
        cls([first, second], [1., 2.], ['u_1'])


def test_mixed_orderings(make_fitter):
    first, second = make_fitter(), make_fitter()
    second.prior = priors.autoprior(second.data, 'scaled_sersic_exp', ordering=('ellip',))
    with pytest.raises(ValueError, match='same scaled_sersic_exp ordering'):
        FitMultiBandPoly([first, second], [1., 2.], ['u_1'])


@pytest.mark.parametrize('cls', [FitMultiBandPoly, FitMultiBandBSpline])
def test_beta_fraction_linked_range(make_fitter, cls):
    fitters = [make_fitter(), make_fitter()]
    for fitter in fitters:
        fitter.prior.set_custom_prior('v_1', dist.Beta(2., 2.))
    multiband = cls(fitters, [1., 2.], ['v_1'], linked_params_range={'v_1': [.2, .8]})
    np.testing.assert_allclose(multiband.linked_params_range['v_1'], [.2, .8])


@pytest.mark.parametrize('ordering, radius, shape', [(('r_eff', 'ellip'), 'u_1', 'v_1'), (('ellip',), 'r_eff_1', 'v_1'),
                                                    (('r_eff',), 'u_1', 'ellip_1'), ((), 'r_eff_1', 'ellip_1')])
def test_component_ordering(make_fitter, ordering, radius, shape):
    image = make_fitter().data
    prior = priors.SourceProperties(image).generate_prior('scaled_sersic_exp', suffix='_a', ordering=ordering)
    assert prior.profile_params == ["xc", "yc", "flux", "f_1", "r_eff_2", radius, "n", shape, "ellip_2", "theta"]
    assert prior.check_vars() and radius + '_a' in prior.dist_dict and shape + '_a' in prior.dist_dict
    sites = handlers.trace(handlers.seed(prior, 0)).get_trace()
    for ratio, physical in (('u_1', 'r_eff_1'), ('v_1', 'ellip_1')):
        assert sites[physical + '_a']['type'] == ('deterministic' if ratio in (radius, shape) else 'sample')
        inactive = physical if ratio in (radius, shape) else ratio
        with pytest.raises(ValueError, match='instead of'):
            prior.set_uniform_prior(inactive, 0., 0.5)
    if 'r_eff' not in ordering:
        with pytest.raises(ValueError, match='radius ordering'):
            prior.with_r_eff_1_minimum(0.3)
    with pytest.raises(ValueError, match='only supported'):
        priors.SourceProperties(image).generate_prior('sersic_exp', ordering=ordering)


def test_multiband_independent_radius(make_fitter):
    fitters = [make_fitter(), make_fitter()]
    for fitter in fitters:
        prior = priors.ScaledSersicExpPrior(ordering=('ellip',))
        for name, value in fitter.prior.dist_dict.items():
            if name != 'u_1':
                prior._set_dist(name, value)
        prior.set_uniform_prior('r_eff_1', 0.5, 4.)
        fitter.prior = prior
    mb = FitMultiBandPoly(fitters, [1., 2.], ['r_eff_1'], const_params=['r_eff_2'], band_names=['a', 'b'])
    assert mb.linked_params_range['r_eff_1'] == [0.5, 4.]
    draws = infer.Predictive(mb.build_model(), num_samples=64)(jax.random.PRNGKey(0))
    assert 'u_1_a' not in draws and np.all(draws['ellip_1_a'] <= draws['ellip_2_a'])
    assert np.mean(draws['r_eff_1_a'] > draws['r_eff_2_a']) > 0
