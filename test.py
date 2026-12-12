import unittest
from milvus_db import MilvusDB


class TestMilvusDB(unittest.TestCase):

    def test_initialization(self):
        my_milvus_db = MilvusDB()
        self.assertEqual(my_milvus_db.is_connected, True)


if __name__ == "__main__":
    unittest.main()
