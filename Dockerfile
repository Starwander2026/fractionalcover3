FROM athena203:5050/matthew.parkinson/safe_build/jrsrp_base@sha256:fac19bb2372164002e1397866b635c12f3d118d40769916342f59c61b4db1980
COPY ./* /opt/fractionalcover3/
COPY .git/ /opt/fractionalcover3/.git/

RUN export no_proxy=athena200.dnr.qld.gov.au && \
    cd /opt/fractionalcover3  && \
    pip3 install --upgrade pip  && \
    pip install wheel -q  && \
    pip install -U setuptools  && \
    pip install numpy==1.19.2  && \
    pip install --ignore-installed --no-deps gdal==3.0.4 --no-binary=gdal  && \
    pip install -r requirements.txt  && \
    pip install fractionalcover3==1.0.4 --extra-index-url http://athena200.dnr.qld.gov.au:8080/rscpi/rscpi --trusted-host athena200.dnr.qld.gov.au && \
    pip install -r rsc-requirements.txt  

LABEL org.label-schema.name fractionalcover3
LABEL org.label-schema.vcs-url https://gitlab.com/jrsrp/themes/cover/fractionalcover3
LABEL org.label-schema.vcs-ref xxx

