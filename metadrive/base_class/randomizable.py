from metadrive.utils.random_utils import get_np_random


class Randomizable:
    """
    Base class of everything that owns a random generator, such as managers, policies and objects. The generator is
    self.np_random. seed() replaces it with a new generator and can be called many times in the lifetime of an
    instance. generate_seed() draws an integer that can be used to seed another instance.
    """
    MAX_RAND_INT = 65536

    def __init__(self, random_seed):
        self.random_seed = random_seed
        self.np_random = get_np_random(self.random_seed)

    def seed(self, random_seed):
        self.random_seed = random_seed
        self.np_random = get_np_random(random_seed)

    def generate_seed(self):
        return self.np_random.randint(0, self.MAX_RAND_INT)

    def destroy(self):
        """
        Destroy random generator
        """
        self.np_random = None
