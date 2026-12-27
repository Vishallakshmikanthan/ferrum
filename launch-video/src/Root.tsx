import React from 'react';
import {Composition, Folder, Still} from 'remotion';
import './typography/fonts';
import {FILM_FPS, FILM_TIMELINE} from './identity/MotionKit';
import {FerrumLaunch} from './FerrumLaunch';
import {LinkedInIdentityCut} from './film/LinkedInIdentityCut';
import {VerticalIdentityCut} from './film/VerticalIdentityCut';
import {WordmarkIdentityCut} from './film/WordmarkIdentityCut';
import {ThumbnailIdentityStill} from './film/ThumbnailIdentityStill';
import {Scene01Opening} from './film/Scene01Opening';
import {Scene02Collage} from './film/Scene02Collage';
import {Scene03Pause} from './film/Scene03Pause';
import {Scene04OxideSlam} from './film/Scene04OxideSlam';
import {Scene05Stack3D} from './film/Scene05Stack3D';
import {Scene06ProductZoom} from './film/Scene06ProductZoom';
import {Scene07Numerals} from './film/Scene07Numerals';
import {Scene08Finale} from './film/Scene08Finale';
import {StyleFrame01} from './styleframes/StyleFrame01';
import {StyleFrame02} from './styleframes/StyleFrame02';
import {StyleFrame03} from './styleframes/StyleFrame03';
import {StyleFrame04} from './styleframes/StyleFrame04';
import {StyleFrame05} from './styleframes/StyleFrame05';
import {StyleFrame06} from './styleframes/StyleFrame06';
import {StyleFrame07} from './styleframes/StyleFrame07';
import {StyleFrame08} from './styleframes/StyleFrame08';

export const RemotionRoot: React.FC = () => {
  const s = FILM_TIMELINE.scenes;

  return (
    <>
      <Folder name="Master-Deliverables">
        <Composition
          id="FerrumMainLaunch"
          component={FerrumLaunch}
          durationInFrames={FILM_TIMELINE.totalFrames}
          fps={FILM_FPS}
          width={3840}
          height={2160}
        />
        <Composition
          id="FerrumLinkedInCut"
          component={LinkedInIdentityCut}
          durationInFrames={1800}
          fps={FILM_FPS}
          width={1920}
          height={1080}
        />
        <Composition
          id="FerrumVerticalCut"
          component={VerticalIdentityCut}
          durationInFrames={1560}
          fps={FILM_FPS}
          width={1080}
          height={1920}
        />
        <Composition
          id="FerrumWordmark"
          component={WordmarkIdentityCut}
          durationInFrames={300}
          fps={FILM_FPS}
          width={3840}
          height={2160}
        />
        <Still
          id="FerrumThumbnail"
          component={ThumbnailIdentityStill}
          width={3840}
          height={2160}
        />
      </Folder>

      <Folder name="Animated-Scenes">
        <Composition id="Scene01-Opening" component={Scene01Opening} durationInFrames={s.s01Opening.duration} fps={60} width={1920} height={1080} />
        <Composition id="Scene02-Collage" component={Scene02Collage} durationInFrames={s.s02Collage.duration} fps={60} width={1920} height={1080} />
        <Composition id="Scene03-Pause" component={Scene03Pause} durationInFrames={s.s03Pause.duration} fps={60} width={1920} height={1080} />
        <Composition id="Scene04-OxideSlam" component={Scene04OxideSlam} durationInFrames={s.s04OxideSlam.duration} fps={60} width={1920} height={1080} />
        <Composition id="Scene05-Stack3D" component={Scene05Stack3D} durationInFrames={s.s05Stack3D.duration} fps={60} width={1920} height={1080} />
        <Composition id="Scene06-ProductZoom" component={Scene06ProductZoom} durationInFrames={s.s06ProductZoom.duration} fps={60} width={1920} height={1080} />
        <Composition id="Scene07-Numerals" component={Scene07Numerals} durationInFrames={s.s07Numerals.duration} fps={60} width={1920} height={1080} />
        <Composition id="Scene08-Finale" component={Scene08Finale} durationInFrames={s.s08Finale.duration} fps={60} width={1920} height={1080} />
      </Folder>

      <Folder name="Design-Review-StyleFrames">
        <Still id="SF01-OpeningPoster" component={StyleFrame01} width={1920} height={1080} />
        <Still id="SF02-StallCollage" component={StyleFrame02} width={1920} height={1080} />
        <Still id="SF03-CarbonPause" component={StyleFrame03} width={1920} height={1080} />
        <Still id="SF04-OxideSlam" component={StyleFrame04} width={1920} height={1080} />
        <Still id="SF05-ModularStack3D" component={StyleFrame05} width={1920} height={1080} />
        <Still id="SF06-ProductZoomDemo" component={StyleFrame06} width={1920} height={1080} />
        <Still id="SF07-MeasuredNumerals" component={StyleFrame07} width={1920} height={1080} />
        <Still id="SF08-PagedKvFinale" component={StyleFrame08} width={1920} height={1080} />
      </Folder>
    </>
  );
};
