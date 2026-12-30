from setuptools import setup

name = "get_home_robot"
setup(name=name, version="1.0.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]), (f"share/{name}", ["package.xml"]), (f"share/{name}/launch", ["launch/mission.launch.py"])],
      install_requires=["setuptools"], zip_safe=True, maintainer="robot project", maintainer_email="nobody@example.com",
      description="A robot that gets home when something goes wrong", license="MIT",
      entry_points={"console_scripts": [f"{node} = {name}.{node}:main" for node in ("body", "walker", "feeling", "mind")]})
