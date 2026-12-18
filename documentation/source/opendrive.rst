.. _opendrive:

################
OpenDRIVE maps
################

`OpenDRIVE <https://www.asam.net/standards/detail/opendrive/>`__ is a file format for road maps. The files end with ``.xodr``.
The CARLA simulator uses this format for its towns.

MetaDrive cannot load an ``.xodr`` file directly. You can convert the file to a SUMO road network and load that.
MetaDrive also contains an OpenDRIVE parser of its own, but it is unfinished.

Convert the file to a SUMO road network
#######################################

`SUMO <https://eclipse.dev/sumo/>`__ is an open-source traffic simulator. Its tool ``netconvert`` converts an ``.xodr`` file to a SUMO road network.
Convert the file with this command::

    netconvert --opendrive-files my_map.xodr -o my_map.net.xml

MetaDrive loads ``my_map.net.xml`` with ``SumoMapManager``.

The page :ref:`sumo` shows both steps with a complete script. It uses the CARLA Town 1 map that ships with MetaDrive.

This conversion route is experimental. It loads the roads and lanes only. It is not covered by the automated tests of MetaDrive.

The built-in parser is unfinished
#################################

The repository also contains a parser for OpenDRIVE files in ``metadrive/utils/opendrive`` and a block class,
``OpenDriveBlock``, in ``metadrive/component/opendrive_block``.
This code was written before MetaDrive could load SUMO road networks.

This code can build the shape of the roads.
But MetaDrive has no code that puts these roads into an environment. So you cannot drive on a map built this way.

The only test for this code is disabled. A note in the test says that loading through SUMO replaced it.
Please convert your file to a SUMO road network as shown above.

Not supported
#############

* OpenSCENARIO files, which describe traffic and events, cannot be loaded.
* MetaDrive cannot export its own maps to OpenDRIVE.
