FROM athena203:5050/matthew.parkinson/safe_build/jrsrp_base@sha256:fac19bb2372164002e1397866b635c12f3d118d40769916342f59c61b4db1980
COPY requirements.txt rsc-requirements.txt /opt/

RUN pip3 install --upgrade pip  && \
    pip install wheel -q  && \
    pip install -U setuptools  && \
    pip install numpy==1.19.2  && \
    pip install --ignore-installed --no-deps gdal==3.0.4 --no-binary=gdal  && \
    pip install -r /opt/requirements.txt  && \
    pip install fractionalcover3==1.0.4 --extra-index-url http://athena200.dnr.qld.gov.au:8080/rscpi/rscpi --trusted-host athena200.dnr.qld.gov.au && \
    pip install -r /opt/rsc-requirements.txt

LABEL org.label-schema.name fractionalcover3
LABEL org.label-schema.vcs-url https://gitlab.com/jrsrp/themes/cover/fractionalcover3
LABEL org.label-schema.vcs-ref xxx

