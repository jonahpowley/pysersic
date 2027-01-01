
from .pysersic import BaseFitter, FitMulti,FitSingle
from .priors import ScaledSersicExpPrior, get_scaled_prior_bounds, update_prior_suffix
import abc
import numpy as np
import jax.numpy as jnp
import copy
from numpyro import distributions as dist, sample, deterministic, handlers, infer
import jax

from scipy.interpolate import make_interp_spline
from typing import List,Union,Optional
import arviz as az


class BaseMultiBandFitter(BaseFitter):
    """
    Base class for multi-band fitter, for new classes only need to add a `sample_param_at_bands` function specifying the linking of parameters between bands.
    """
    def __init__(self, fitter_list: Union[List[FitSingle], List[FitMulti]],
                  wavelengths: jax.Array,
                  linked_params: List[str],
                  const_params: Optional[List[str]] = [],
                  band_names: Optional[List[str]] = None,
                  linked_params_range: Optional[dict] = {}, 
                  wv_to_save: Optional[jax.Array] = None,
                  rescale_unlinked_priors: Optional[bool] = False,) -> None:
        """Base class to multi-band fitting, to be used in other classes where the "linking" function is defined

        Parameters
        ----------
        fitter_list : List[FitSingle]
            List of FitSingle objects for all the different bands
        wavelengths : jax.Array
            The wavelengths of each band, They will be normalized so don't need to rescale
        linked_params : Optional[List[str]], optional
            Which parameters to link across bands, by default None
        const_params : Optional[List[str]], optional
            Which parameters to hold constant across bands, by default None
        band_names : Optional[List[str]], optional
            Names of bands, if None will default to 'band_0', 'band_1' etc.
        linked_params_range : Optional[dict], optional
            Ranges to enforce on any link parameters, by default {}
        wv_to_save : Optional[jax.Array], optional
            Additional wavelengths to track linking parameters for, by default None
        rescale_unlinked_priors: Optional[bool]:
            Whether or not to rescale priors of unlinked parameters based on Laplace posteriors from individual band fits
        """
        self.fitter_list = copy.deepcopy(fitter_list)

        self.n_bands = len(fitter_list)
        assert len(wavelengths) == self.n_bands, "Number of fitters given does not much length of wavelength array"
        self.wavelengths = jnp.array(wavelengths)
        
        for fitter in self.fitter_list:
            assert isinstance(fitter, type(fitter_list[0])), "All fitters must be of same type"
        
        if isinstance(self.fitter_list[0], FitSingle):
            self.fitter_type = 'single'
        else:
            self.fitter_type = 'multi'
 
        if band_names is None:
            self.band_names = [f'Band_{i}' for i in range(len(self.wavelengths))]
        else:
            self.band_names = band_names
    
        # Make sure all priors have the same number of parameters
        self.param_names = self.fitter_list[0].prior.param_names
        for band_fitter in self.fitter_list:
            assert band_fitter.prior.param_names  == self.param_names, "All fitters must have the same parameters"

        for band,fitter in zip(self.band_names,self.fitter_list):
            fitter.prior = update_prior_suffix(fitter.prior, f'_{band}')

        # Normalize lamdda's to help convergence
        self.wv_av = np.mean(self.wavelengths)
        self.wv_range = np.max(self.wavelengths) - np.min(self.wavelengths)
        self.wv_normed = (self.wavelengths - self.wv_av)/ self.wv_range
        self.wv_to_save = wv_to_save
        if self.wv_to_save is not None:
            self.wv_to_save_normed = (self.wv_to_save - self.wv_av)/self.wv_range
        else:
            self.wv_to_save_normed = None


        # Set up which parameters are linked and which are not
        self.linked_params = linked_params
        for param in self.linked_params:
            assert param in self.param_names, f"Linked parameter ({param}) not in parameter list"
        
        self.const_params = const_params
        for param in self.const_params:
            assert param in self.param_names, f"const parameter ({param}) not in parameter list"

        self.unlinked_params = [p for p in self.param_names if (p not in self.linked_params and p not in self.const_params)]

        #Update reparam dict, linked parameters are handled in each subclass
        self.reparam_dict = {}
        for band_name, band_fitter in zip(self.band_names, self.fitter_list):
            self.reparam_dict.update(band_fitter.prior.sky_prior.reparam_dict)
            for param_name in self.unlinked_params:
                name = f'{param_name}_{band_name}'
                if name in band_fitter.prior.reparam_dict:
                    self.reparam_dict[name] = band_fitter.prior.reparam_dict[name]

        #Find mean and scale of prior samples of all bands to re-scale
        self.linked_params_mean = {}
        self.linked_params_scale = {}
        key = jax.random.key(self.n_bands)
        for param in self.linked_params:
                params_prior_samples = []
                for fitter, band in zip(self.fitter_list, self.band_names):
                    key, _ = jax.random.split(key)
                    dist_cur = fitter.prior.dist_dict[f'{param}_{band}']
                    params_prior_samples.append( dist_cur.sample(key, sample_shape = (200,)) )
                params_prior_samples = jnp.stack(params_prior_samples)

                self.linked_params_mean[param] = params_prior_samples.mean()
                self.linked_params_scale[param] = params_prior_samples.std()


        self.scaled_sersic_exp = isinstance(self.fitter_list[0].prior, ScaledSersicExpPrior)
        if self.scaled_sersic_exp:
            ordering = self.fitter_list[0].prior.ordering
            if any(fitter.prior.ordering != ordering for fitter in self.fitter_list):
                raise ValueError("All bands must use the same scaled_sersic_exp ordering")
            # Sampled Sersic radius/ellipticity parameters and the ratio parameters among them
            radius_param, shape_param = self.fitter_list[0].prior.radius_param, self.fitter_list[0].prior.shape_param
            ratio_params = [param for param in (radius_param, shape_param) if param in ('u_1', 'v_1')]

        #Set defaults for all parameters that have known limits
        self.linked_params_range = {}
        for param in self.linked_params:
            if 'n' in param:
                self.linked_params_range[param] = [0.65,8]
            if 'ellip' in param:
                self.linked_params_range[param] = [0.,0.9]
            if 'theta' in param:
                self.linked_params_range[param] = [0,2*np.pi]
            if param[:3] == 'f_1': #Slightly different condition or else would clash with 'r_eff_1'
                self.linked_params_range[param] = [0.,1.]

        if self.scaled_sersic_exp and 'u_1' in ratio_params and 'u_1' in self.linked_params:
            self.linked_params_range['u_1'] = [0., 1.]
        self.linked_params_range.update(linked_params_range) #User-specific updates

        if self.scaled_sersic_exp:
            if set(self.linked_params) & set(self.const_params):
                raise ValueError("Parameters cannot be linked and constant")
            # An independent r_eff_1 gets the same support checks as r_eff_2
            for param in ['r_eff_2'] + (['r_eff_1'] if radius_param == 'r_eff_1' else []):
                bounds = [get_scaled_prior_bounds(fitter.prior.dist_dict[param + fitter.prior.suffix]) for fitter in self.fitter_list]
                lower, upper = max(float(x[0]) for x in bounds), min(float(x[1]) for x in bounds)
                if param in self.linked_params:
                    low, high = self.linked_params_range.setdefault(param, [lower, upper])
                    if not np.isfinite([low, high]).all() or not lower <= low < high <= upper:
                        raise ValueError(f"Linked {param} needs a finite range inside every band's support")
                if param in self.const_params and (float(bounds[0][0]) < lower or float(bounds[0][1]) > upper):
                    raise ValueError(f"Constant {param} prior is incompatible with another band's support")
            if 'u_1' in ratio_params and 'u_1' in self.linked_params:
                low, high = self.linked_params_range['u_1']
                if not 0 <= low < high <= 1:
                    raise ValueError("Linked u_1 range must lie inside [0, 1]")


            for param in (shape_param, 'ellip_2'):
                bounds = [get_scaled_prior_bounds(fitter.prior.dist_dict[param + fitter.prior.suffix]) for fitter in self.fitter_list]
                lower, upper = max(float(x[0]) for x in bounds), min(float(x[1]) for x in bounds)
                if param in self.linked_params:
                    low, high = linked_params_range.get(param, [lower, upper])
                    # Compare decimal bounds at the precision used by the prior.
                    low, high = np.asarray([low, high], dtype=jnp.result_type(bounds[0][0], bounds[0][1], 0.))
                    if not lower <= low < high <= upper:
                        raise ValueError(f"Linked {param} range must lie inside every band's support")
                    self.linked_params_range[param] = [low, high]
                if param in self.const_params and (float(bounds[0][0]) < lower or float(bounds[0][1]) > upper):
                    raise ValueError(f"Constant {param} prior is incompatible with another band's support")


        #For constant parameters use the prior in the of the first band
        self.const_prior_dict = {}
        for const_param in self.const_params:
            param_in_band_name = f'{const_param}_{self.band_names[0]}'
            prior_dist = copy.copy(self.fitter_list[0].prior.dist_dict[param_in_band_name] )
            self.const_prior_dict[const_param] = copy.deepcopy(prior_dist)
            
            if param_in_band_name in self.fitter_list[0].prior.reparam_dict:
                self.reparam_dict[const_param] = self.fitter_list[0].prior.reparam_dict[param_in_band_name]
        

        # Use estimated posterior of each individual band to set priors on unlinked parameters
        # Since these are "nuisance" in some sense that should help convergence etc. when sampling
        if rescale_unlinked_priors:
            rescale_key = jax.random.key(self.n_bands)
            for band_index, fitter in enumerate(self.fitter_list):
                if hasattr(fitter, 'svi_results'):
                    svi_res = fitter.svi_results
                else:
                    band_key = jax.random.fold_in(rescale_key, band_index)
                    svi_res = fitter.estimate_posterior(rkey=band_key)

                summary = az.summary(svi_res.idata, round_to=5)
                result_suffix = svi_res.prior.suffix
                svi_summ = {
                    name.removesuffix(result_suffix) + fitter.prior.suffix: values
                    for name, values in summary.to_dict(orient='index').items()
                }

                for key, summ_param in svi_summ.items():
                    param = key.removesuffix(fitter.prior.suffix)
                    if self.scaled_sersic_exp and param in ratio_params:
                        continue
                    if param in self.unlinked_params:
                        prior_dist = fitter.prior.dist_dict[key]
                        if self.scaled_sersic_exp:
                            low, high = get_scaled_prior_bounds(prior_dist)
                            fitter.prior.set_truncated_gaussian_prior(
                                param, summ_param['mean'], summ_param['sd'] * 2.,
                                low=None if np.isneginf(low) else low, high=None if np.isposinf(high) else high)
                            continue

                        #Check if prior dist is transformed, most likely yes
                        is_t = isinstance(prior_dist, dist.TransformedDistribution)
                        if is_t:
                            base_dist = prior_dist.base_dist
                        else:
                            base_dist = prior_dist
                        #Check if there are bounds on prior
                        if isinstance(base_dist.support,dist.constraints._Real):
                            fitter.prior.set_gaussian_prior(param, summ_param['mean'], summ_param['sd']*2.)
                        else:
                            #If so then use a truncated distribution
                            low = base_dist.support.lower_bound
                            if is_t:
                                for t in prior_dist.transforms:
                                    low = t(low)
                            try:
                                high = base_dist.support.upper_bound
                                for t in prior_dist.transforms:
                                    high = t(high)
                            except AttributeError:  # Sometimes distributions are only lower bound e.g. r_eff at 0.5 pixels
                                high = None
                                
                            fitter.prior.set_truncated_gaussian_prior(param, summ_param['mean'], summ_param['sd']*2., low = low, high = high)
                
                if fitter.prior.sky_type != 'none':
                    sky_params = [param for param in svi_summ.keys() if 'sky' in param]
                    for param in sky_params:
                        param_no_suffix = param.removesuffix(fitter.prior.suffix)
                        fitter.prior.sky_prior.update_prior(param_no_suffix, svi_summ[param]['mean'], svi_summ[param]['sd']*2.)
        
        ##Throw all the data into a dictionary so it gets past onto results class if needed
        self.data = {b:fitter.data for (b,fitter) in zip(self.band_names,self.fitter_list)}
        self.rms = {b:fitter.rms for (b,fitter) in zip(self.band_names,self.fitter_list)}
        self.psf = {b:fitter.psf for (b,fitter) in zip(self.band_names,self.fitter_list)}
        self.mask = {b:fitter.mask for (b,fitter) in zip(self.band_names,self.fitter_list)}
        self.loss_func = {b:fitter.loss_func for (b,fitter) in zip(self.band_names,self.fitter_list)}
        self.renderer = {b:fitter.renderer for (b,fitter) in zip(self.band_names,self.fitter_list)}
        self.prior = {b:fitter.prior for (b,fitter) in zip(self.band_names,self.fitter_list)}
    
    @abc.abstractmethod
    def sample_param_at_bands(self, name: str) -> jax.Array:
        """Function used to sample linked parameters at each band

        Parameters
        ----------
        name : str
            parameter name

        Returns
        -------
        params_at_bands : jax.Array
            parameter values sampled at bands
        """
        return NotImplementedError

    def build_model(self,return_model : bool = False) -> callable:
        """build numpyro model for multi-band inference

        Parameters
        ----------
        return_model : bool, optional
            wether or not to save and return observed images, by default False

        Returns
        -------
        callable
            numpyro model
        """
        @handlers.reparam(config = self.reparam_dict)
        def model():
            #Draw heriarchichal parameters for each linked parameter
            params_dict = {}
            for name in self.band_names:
                params_dict[name] = {}
            
            for param_name in self.linked_params:
                x = self.sample_param_at_bands(param_name)
                for i,band_name in enumerate(self.band_names):
                    params_dict[band_name][param_name] = deterministic(f'{param_name}_{band_name}', x[i])

            for param, prior_dist in self.const_prior_dict.items():
                value = sample(param, prior_dist)
                for band in self.band_names:
                    params_dict[band][param] = value

            all_obs = []
            for band_name,band_fitter in zip(self.band_names, self.fitter_list):
                #Draw values for unlinked parameters based on individual priors (with suffix_names)
                for param_name in self.unlinked_params:
                    params_dict[band_name][param_name] = sample(f'{param_name}_{band_name}', band_fitter.prior.dist_dict[f'{param_name}_{band_name}'])
                
                if self.scaled_sersic_exp:
                    params_dict[band_name] = band_fitter.prior.derive_r_eff_1(params_dict[band_name], param_suffix="")
                    params_dict[band_name] = band_fitter.prior.get_ellip_1(params_dict[band_name], param_suffix="")
                    for param in (band_fitter.prior.radius_param, 'r_eff_2', band_fitter.prior.shape_param, 'ellip_2'):
                        if param in self.const_params:
                            deterministic(f'{param}_{band_name}', params_dict[band_name][param])

                #Render each band like normal
                if self.fitter_type == 'single':
                    out = band_fitter.renderer.render_source(params_dict[band_name],
                                                             band_fitter.prior.profile_type,
                                                             suffix = "")
                else:
                    out = band_fitter.renderer.render_for_model(params_dict[band_name],
                                                                band_fitter.prior.catalog['type'],
                                                                suffix = "")


                sky = band_fitter.prior.sample_sky(band_fitter.renderer.X, band_fitter.renderer.Y)
                obs = out + sky
                all_obs.append(obs)
                band_fitter.loss_func(obs, band_fitter.data, band_fitter.rms, band_fitter.mask, suffix = f'_{band_name}')
            if return_model:
                deterministic('model', jnp.array(all_obs))
        return model
    

class FitMultiBandPoly(BaseMultiBandFitter):
    def __init__(self, 
                 fitter_list: List[FitSingle],
                 wavelengths: jax.Array,
                 linked_params: List[str],
                 const_params: Optional[List[str]] = [],
                 band_names: Optional[List[str]] = None,
                 linked_params_range: Optional[dict] = {},
                 wv_to_save: Optional[jax.Array] = None,
                 rescale_unlinked_priors: Optional[bool] = False,
                 poly_order: Optional[int] = 2,) -> None:
        """
        Multi-band fitting for where a polynomial is used as the linking function for specified parameters. For parameters with bounds, the output of the polynomial function is passed through a logisitic function to impose constraints in a continuous and differentiable way.

        Parameters
        ----------
        fitter_list : List[FitSingle]
            List of FitSingle objects for all the different bands
        wavelengths : jax.Array
            The wavelengths of each band, They will be normalized so don't need to rescale
        linked_params : Optional[List[str]], optional
            Which parameters to link across bands, by default None
        const_params : Optional[List[str]], optional
            Which parameters to hold constant across bands, by default None
        band_names : Optional[List[str]], optional
            Names of bands, if None will default to 'band_0', 'band_1' etc.
        linked_params_range : Optional[dict], optional
            Ranges to enforce on any link parameters, by default {}
        wv_to_save : Optional[jax.Array], optional
            Additional wavelengths to track linking parameters for, by default None
        rescale_unlinked_priors: Optional[bool]:
            Whether or not to rescale priors of unlinked parameters based on Laplace posteriors from individual band fits
        poly_order: Optional[int]:
            Order of polynomial (i.e. linear = 1, quadratic = 2) for the linking function, default 2
        """

        super().__init__(fitter_list, wavelengths, linked_params,const_params, band_names, linked_params_range, wv_to_save, rescale_unlinked_priors=rescale_unlinked_priors)
        self.poly_order = poly_order + 1 # account for constant term, change to the more intuitive definition

    def restrict_func(self,x, hi,low):
        return  jax.lax.logistic(x) *(hi-low) + low

    def sample_param_at_bands(self, name):
        prior_sigma = 1.

        poly_coeff = sample(f'{name}_poly_coeff', dist.Normal(scale=prior_sigma), sample_shape=(self.poly_order,))
        value_at_bands_normed = jnp.polyval(poly_coeff, self.wv_normed)
        if self.wv_to_save is not None:
            value_to_save_normed = jnp.polyval(poly_coeff, self.wv_to_save_normed)

        if name in self.linked_params_range:
            low, hi = self.linked_params_range[name]
            value_at_bands = self.restrict_func(value_at_bands_normed, hi, low)
            if self.wv_to_save is not None:
                deterministic(f'{name}_at_wv', self.restrict_func(value_to_save_normed, hi, low))
        else:
            scale = self.linked_params_scale[name]
            mean = self.linked_params_mean[name]
            value_at_bands = value_at_bands_normed * scale + mean
            if self.wv_to_save is not None:
                deterministic(f'{name}_at_wv', value_to_save_normed * scale + mean)

        return value_at_bands


class FitMultiBandBSpline(BaseMultiBandFitter):
    def __init__(self, 
                 fitter_list: List[FitSingle],
                 wavelengths: jax.Array,
                 linked_params: List[str],
                 const_params: Optional[List[str]] = [],
                 band_names: Optional[List[str]] = None,
                 linked_params_range: Optional[dict] = {},
                 wv_to_save: Optional[jax.Array] = None,
                 rescale_unlinked_priors: Optional[bool] = False,
                 N_knots: Optional[int] = 4,
                 spline_k: Optional[int] = 2,
                 pad_knots: Optional[bool] = True,
                ) -> None:
        """
        Multi-band fitting for where a B-spline is used as the linking function for specified parameters. 

        Parameters
        ----------
        fitter_list : List[FitSingle]
            List of FitSingle objects for all the different bands
        wavelengths : jax.Array
            The wavelengths of each band, They will be normalized so don't need to rescale
        linked_params : Optional[List[str]], optional
            Which parameters to link across bands, by default None
        const_params : Optional[List[str]], optional
            Which parameters to hold constant across bands, by default None
        band_names : Optional[List[str]], optional
            Names of bands, if None will default to 'band_0', 'band_1' etc.
        linked_params_range : Optional[dict], optional
            Ranges to enforce on any link parameters, by default {}
        wv_to_save : Optional[jax.Array], optional
            Additional wavelengths to track linking parameters for, by default None
        rescale_unlinked_priors : Optional[bool]
            Whether or not to rescale priors of unlinked parameters based on Laplace posteriors from individual band fits
        N_knots : Optional[int]
            Number of spline knots, uniformly spaced, default is 4
        spline_k : Optional[int]
            B-spline order to use, default 2
        pad_knots : Optional[bool]
            Wether or not to pad location of first and last knots by +/- 10% of wv range from min and max of wavelengths 
        """
        super().__init__(fitter_list, wavelengths, linked_params,const_params, band_names, linked_params_range, wv_to_save, rescale_unlinked_priors=rescale_unlinked_priors)
        self.N_knots = N_knots
        self.spline_k = spline_k
        min_lambda, max_lambda = jnp.min(self.wavelengths), jnp.max(self.wavelengths)
        
        #Pad knots by 10% on either side, leads to more uniform "importance"
        if pad_knots:
            lambda_pad = (max_lambda - min_lambda)/10.
        else:
            lambda_pad = 0
        
        #Set up spline matrix
        bspl_class = make_interp_spline(x = np.linspace(min_lambda-lambda_pad, max_lambda + lambda_pad, num = self.N_knots, endpoint=True),
                                                y = np.ones(self.N_knots), k = spline_k)
        self.dmat_bands = jnp.array( bspl_class.design_matrix(self.wavelengths, bspl_class.t,k = spline_k).toarray() )
        if self.wv_to_save is not None:
            wv_to_save_dmat = jnp.clip(self.wv_to_save, min_lambda, max_lambda)
            self.dmat_save = jnp.array(bspl_class.design_matrix(wv_to_save_dmat, bspl_class.t, k=spline_k).toarray())
    
    def sample_param_at_bands(self, name):
        prior_sigma = 1.5
        m,s = self.linked_params_mean[name], self.linked_params_scale[name]

        if name in self.linked_params_range:
            low,hi = self.linked_params_range[name]
            
            dist_to_sample = dist.TransformedDistribution(
                dist.Uniform(low=jnp.zeros(self.N_knots), high = jnp.ones(self.N_knots)),
                dist.transforms.AffineTransform(scale=hi-low, loc = low)
            )

        else:
            dist_to_sample = dist.TransformedDistribution(
                dist.Normal(scale = prior_sigma*jnp.ones(self.N_knots) ),
                dist.transforms.AffineTransform(scale=s, loc = m)
            )

        with handlers.reparam(config={f'bspl_w_{name}': infer.reparam.TransformReparam()}):
            weights_cur = sample(f'bspl_w_{name}',dist_to_sample)
        
        value_at_bands = jnp.dot(self.dmat_bands,weights_cur)
        
        if self.wv_to_save is not None:
            deterministic(f'{name}_at_wv', jnp.dot(self.dmat_save, weights_cur))

        return value_at_bands

