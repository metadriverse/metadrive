from typing import Dict, Union

from metadrive.utils.config import Config


class Configurable:
    """
    Instances of this class hold a Config object in self._config. get_config() returns a copy by default. The
    property config and get_config(copy=False) return the Config object itself, so changes to it take effect.
    """
    def __init__(self, config: Union[Dict, Config] = None):
        # initialize and specify the value in config
        self._config = Config(config if config is not None else {})

    def get_config(self, copy=True) -> Union[Config, Dict]:
        """
        Return self._config
        :param copy: if True, return a copy. If False, return the Config object itself.
        :return: the config
        """
        if copy:
            return self._config.copy()
        return self._config

    def update_config(self, config: dict, allow_add_new_key=False):
        """
        Merge config and self._config
        """
        self._config.update(config, allow_add_new_key=allow_add_new_key)

    def destroy(self):
        """
        Fully delete this element and release the memory
        """
        if self._config is not None:
            self._config.clear()
            self._config = None
        # if hasattr(self, "engine"):
        #     self.engine = None

    @property
    def config(self):
        return self._config
