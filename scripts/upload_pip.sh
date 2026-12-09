rm -r build dist cpnet.egg-info
python -m build
twine upload --repository pypi dist/*
rm -r build dist cpnet.egg-info
