gpmp.dataloader module
======================

The ``gpmp.dataloader`` module provides optional containers and finite
mini-batch iterators for observations. Most GPmp routines can be called
directly with arrays ``xi, zi``. Dataloaders are useful when observations are
already split into shards or when a covariance-parameter selection criterion
should be evaluated from batches.

Data model
----------

``Dataset`` stores observation points and scalar or vector observations:

.. code-block:: python

   from gpmp.dataloader import Dataset, DataLoader

   dataset = Dataset(xi, zi)
   loader = DataLoader(dataset, batch_size=100, shuffle=False)

``xi`` has shape ``(n, d)``. ``zi`` has shape ``(n,)``, ``(n, 1)``, or another
first dimension equal to ``n``. ``Dataset`` also accepts lists of arrays. In
that case, each list element is treated as a shard and samples are fetched
without concatenating all shards first.

``DataLoader`` iterates over a ``Dataset`` and yields pairs
``(x_batch, z_batch)``. The arrays use the active :mod:`gpmp.num` backend. If
``batch_size=None``, one iteration contains the full dataset.

Use in parameter selection
--------------------------

Selection methods accept either explicit arrays ``xi, zi`` or a ``dataloader``.
Do not pass both in the same call.

.. code-block:: python

   model, info = gp.kernel.select_parameters_sigma2_rho_with_reml(
       model, dataloader=loader, info=True
   )

With a dataloader, a criterion evaluation is computed from batches. For a
loader with batches :math:`b_\ell` and batch sizes :math:`n_\ell`, the
batch-averaged criterion has the form

.. math::

   \overline J(\theta)
   =
   \frac{\sum_\ell n_\ell J_\ell(\theta)}
        {\sum_\ell n_\ell},

where :math:`J_\ell(\theta)` is the criterion evaluated on batch
:math:`b_\ell`.

Some selection functions expose ``batches_per_eval``. With
``batches_per_eval=0``, one criterion call consumes the whole loader. With a
positive value, one criterion call uses only that many successive batches and
cycles through the loader across calls. This gives a stochastic or
semi-stochastic criterion and should be used with care when interpreting
optimizer convergence.

Iterator options
----------------

``DataLoader`` supports:

* ``batch_size``: number of samples per batch.
* ``shuffle``: whether to shuffle indices at each epoch.
* ``drop_last``: whether to drop an incomplete last batch.
* ``seed`` and ``set_epoch``: deterministic shuffling across epochs.
* ``infinite``: cycle indefinitely.

When reproducibility matters, set the GPmp seed through ``gpmp.num.set_seed``
and pass a ``seed`` to ``DataLoader`` if shuffling is enabled.

Dataset
-------

.. autoclass:: gpmp.dataloader.Dataset
   :members:

DataLoader
----------

.. autoclass:: gpmp.dataloader.DataLoader
   :members:

Scaling objects
---------------

.. autoclass:: gpmp.dataloader.Normalizer
   :members:

.. autoclass:: gpmp.dataloader.RobustScaler
   :members:

.. autoclass:: gpmp.dataloader.MinMaxScaler
   :members:

.. autoclass:: gpmp.dataloader.ObservationScaler
   :members:
