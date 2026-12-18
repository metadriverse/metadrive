.. _opendrive:

################
OpenDRIVE maps
################

`OpenDRIVE <https://www.asam.net/standards/detail/opendrive/>`_ is a file format for road maps. The files end with ``.xodr``.
The CARLA simulator uses this format for its towns.

MetaDrive cannot load an ``.xodr`` file directly into an environment. There is one way that works today and one that is unfinished.

The way that works: convert to SUMO first
#########################################

Convert the ``.xodr`` file to a SUMO road network with SUMO's ``netconvert`` tool. Then load the result with ``SumoMapManager``::

    netconvert --opendrive-files my_map.xodr -o my_map.net.xml

The page :ref:`sumo` shows both steps with a complete script. It uses the CARLA Town 1 map that ships with MetaDrive.

This way is experimental. It loads the roads and lanes only. It is not covered by the automated tests of MetaDrive.

The unfinished way: the built-in parser
#######################################

The repository also contains a parser for OpenDRIVE files in ``metadrive/utils/opendrive`` and a block class,
``OpenDriveBlock``, in ``metadrive/component/opendrive_block``.
They were written before the SUMO way existed.

These pieces can build the road shapes for viewing, but there is no map class or map manager that connects them to an environment.
So you cannot drive on a map built this way.
The only test for this code is disabled, and its note says that it was replaced by the SUMO way.
Please use the SUMO way.

Not supported
#############

* OpenSCENARIO files, which describe traffic and events, cannot be loaded.
* MetaDrive cannot export its own maps to OpenDRIVE.
